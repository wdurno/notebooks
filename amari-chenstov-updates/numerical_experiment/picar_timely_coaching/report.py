"""Bounded, artifact-only Plan 19 Fix 8 reporting, with no runtime imports.

Only COMPLETED scalar summaries supply results. Progress is provisional;
checkpoints, frames, video payloads and training code are never opened.
"""

from __future__ import annotations

import copy
from collections import defaultdict
import hashlib
import html
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

from numerical_experiment.picar_initialization_repair import report as _prior


VERSION = "plan19-phase3-fix8-v1"
_TAG = "plan19_phase3_fix8"
DEFAULT_NOTEBOOK = Path(__file__).resolve().parents[1] / "picar/plan19_results.ipynb"
OPERATIONS = {"software", "restoration", "coach_geometry", "teacher_diagnostic", "collection",
              "distillation_features", "distillation", "development", "selection", "features",
              "initial_fit", "initial_archive", "trajectory", "final_audit", "historical_reference"}
ENVIRONMENTS = ("initial_A", "moderate_A")
DIFFICULTIES = ("initial", "medium", "final")
PROVENANCES = ("teacher collection", "student training", "unassisted assessment")
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_PROGRESS_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 160 * 1024 * 1024
MAX_HISTORY_BYTES = 64 * 1024 * 1024
MAX_UNITS = 128
MAX_SCAN_DIRS = 2048
MAX_ROWS = 100_000
_number, _shown, _metric = _prior._number, _prior._shown, _prior._metric
_html, _table, _collapsed, _figure = _prior._html, _prior._table, _prior._collapsed, _prior._figure


class ArtifactError(ValueError):
    """Missing, incompatible, unsafe or out-of-bounds reporting artifact."""


def _require(ok, message):
    if not ok:
        raise ArtifactError("Fix 8: " + message)


def _count(value):
    return type(value) is int and value >= 0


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
        raise ArtifactError(f"Fix 8: nonfinite JSON in {context}: {value}")

    try:
        value = json.loads(data, parse_constant=invalid)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ArtifactError(f"Fix 8: invalid JSON in {context}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON object required: {context}")
    remaining = 500_000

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
                     "nonfinite or nonscalar JSON value")

    visit(value)
    return value


def _rows(value, context):
    _require(isinstance(value, list) and len(value) <= MAX_ROWS
             and all(isinstance(row, dict) for row in value), context + " must be a bounded object list")
    return value


def _version(value):
    if "version" in value:
        _require(value["version"] == VERSION, "version mismatch")
    if "schema_version" in value:
        _require(type(value["schema_version"]) is int and value["schema_version"] == 1,
                 "schema_version must be 1")


def _task(episode):
    value = episode.get("task_return")
    return value if _number(value) else episode.get("raw_return")


def _total(summary):
    return summary["settings"].get("total", summary.get("total", 1024))


def _episode(value, heldout=False):
    _require(type(value.get("success")) is bool, "episode.success must be Boolean")
    for key in ("task_return", "raw_return", "difficulty", "difficulty_start", "difficulty_end"):
        _require(value.get(key) is None or _number(value[key]), "invalid episode." + key)
    for video in _rows(value.get("videos") or [], "episode.videos"):
        _require(isinstance(video.get("path"), str) and bool(video["path"]), "video path required")
    if heldout:
        _require(_number(_task(value)), "held-out task return required")
        _require(not value.get("guidance_active", False) and value.get("guidance_return", 0) in (0, None),
                 "held-out episodes must be unassisted")


def _summary(value):
    _version(value)
    _require(value.get("operation") in OPERATIONS, "unsupported operation")
    settings = value.get("settings")
    _require(isinstance(settings, dict), "settings must be an object")
    _require(settings.get("condition") in (None, "G", "I", "U"), "unknown condition")
    _require(settings.get("seed") is None or _count(settings["seed"]), "invalid settings.seed")
    _require(value.get("active_seconds") is None or
             (_number(value["active_seconds"]) and value["active_seconds"] >= 0), "invalid active_seconds")
    if value["operation"] == "trajectory":
        _require(settings.get("condition") == "G" and _count(settings.get("seed")),
                 "trajectory must identify G and its stream seed")
        _require(_count(_total(value)) and _total(value) > 0, "trajectory total required")
        _require(_count(value.get("n")), "trajectory acquired n required")
    panels = set()
    for panel in _rows(value.get("evaluations", []), "evaluations"):
        _require(panel.get("environment") in ENVIRONMENTS and _count(panel.get("n", 0)),
                 "invalid evaluation environment/n")
        key = panel.get("n", 0), panel["environment"]
        _require(key not in panels, "duplicate evaluation panel")
        panels.add(key)
        _require(panel.get("acquired_count") is None or _count(panel["acquired_count"]),
                 "invalid evaluation acquired_count")
        episodes = _rows(panel.get("episodes"), "evaluation.episodes")
        _require(bool(episodes), "sealed evaluation panel has no episodes")
        for episode in episodes:
            _episode(episode, heldout=True)
    # Flat episodes and panels have different provenance; neither replaces the other.
    for episode in _rows(value.get("episodes", []), "episodes"):
        _episode(episode)
    for key in ("metrics", "coaching_metrics", "action_metrics", "archive_metrics"):
        for row in _rows(value.get(key, []), key):
            _require(row.get("n") is None or (_number(row["n"]) and row["n"] >= 0), "invalid " + key + ".n")
    curves = _rows(value.get("curves", []), "curves")
    if value["operation"] == "distillation":
        _require(bool(curves), "sealed distillation requires curves")
        for row in curves:
            _require(_count(row.get("epoch")) and all(_metric(row, split) is not None
                     for split in ("train", "validation")), "distillation requires epoch and train/validation KL")


def load_report(root):
    """Read bounded progress JSON and sealed summaries, never unsealed results."""
    root = Path(root)
    _require(_safe(root) and (not root.exists() or root.is_dir()), "invalid campaign root")
    total = 0

    def read(path, limit=MAX_JSON_BYTES):
        nonlocal total
        data = _read(path, limit)
        total += len(data)
        _require(total <= MAX_TOTAL_BYTES, "total scalar JSON bound exceeded")
        return _json(data, path)

    progress_path = root / "progress.json"
    progress = read(progress_path, MAX_PROGRESS_BYTES) if progress_path.exists() else {}
    _version(progress)
    for key in ("completed_units", "planned_units", "completed_trajectories"):
        _require(key not in progress or _count(progress[key]), "invalid progress." + key)
    for key in ("charged_seconds", "max_hours", "preparation_budget_h", "protected_learning_h"):
        _require(key not in progress or (_number(progress[key]) and progress[key] >= 0), "invalid progress." + key)
    _require(isinstance(progress.get("active_progress", {}), dict), "active_progress must be an object")
    if "completed_units" in progress and "planned_units" in progress:
        _require(progress["completed_units"] <= progress["planned_units"], "completed units exceed planned units")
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
            _require(len(units) + len(pending) < MAX_UNITS, "unit limit exceeded")
            marker = child / "COMPLETED"
            if not marker.exists():
                pending.append(child.name)
                if (child / "progress.json").exists():
                    preview = read(child / "progress.json", MAX_PROGRESS_BYTES)
                    _version(preview)
                    previews.append({"name": child.name, "progress": preview})
                continue
            _require(_safe(marker) and marker.is_file(), "invalid completion marker")
            summary = read(child / "summary.json")
            _summary(summary)
            units.append({"name": child.name, "path": str(child.resolve()), "summary": summary})
    trajectories = [u for u in units if u["summary"]["operation"] == "trajectory"]
    _require(len({u["summary"]["settings"]["seed"] for u in trajectories}) == len(trajectories),
             "duplicate trajectory stream seed")
    finished = sum(u["summary"]["n"] >= _total(u["summary"]) for u in trajectories)
    complete = (progress.get("status") == "completed" and bool(units) and not pending and finished == 2
                and progress.get("completed_units") == progress.get("planned_units") == len(units))
    references_path = root / "reference_context.json"
    references = read(references_path) if references_path.exists() else {}
    if references:
        _version(references)
        _require(references.get("provenance") == "historical-descriptive-only", "unknown reference provenance")
        for row in _rows(references.get("rows"), "reference rows"):
            _require(row.get("Environment") in ENVIRONMENTS and _count(row.get("Episodes"))
                     and row["Episodes"] > 0 and _count(row.get("Successes"))
                     and row["Successes"] <= row["Episodes"] and _number(row.get("Mean task return")),
                     "invalid historical outcome")
    timing = []
    timing_directory = root / "reporting/guidance_timing"
    if timing_directory.exists():
        _require(_safe(timing_directory), "symlinked timing directory")
        paths = list(timing_directory.glob("*.json"))
        _require(len(paths) <= MAX_UNITS, "timing unit count bound exceeded")
        known = {u["name"] for u in units}
        for path in sorted(paths):
            value = read(path, MAX_PROGRESS_BYTES)
            _version(value)
            _require(value.get("unit") in known, "timing source must be sealed")
            for row in _rows(value.get("rows"), "timing rows"):
                _require(_count(row.get("n")) and isinstance(row.get("delays_s"), list)
                         and all(_number(v) and v >= 0 for v in row["delays_s"]), "invalid cue timing")
            timing.append(value)
    config_path = root / "orchestration/config.json"
    config = read(config_path, MAX_PROGRESS_BYTES) if config_path.exists() else {}
    schema_recovery = "numerical_experiment/picar_timely_coaching/teacher.py" in config.get("sources", {})
    reserve_path = root / "reporting/closing_reserve/protocol.json"
    closing = read(reserve_path, MAX_PROGRESS_BYTES) if reserve_path.exists() else {}
    if closing:
        _require(closing.get("version") == "plan19-phase3-fix8-closing-reserve-v1"
                 and closing.get("absolute_ceiling_hours") == 8.
                 and closing.get("closeout_reserve_hours") == .25, "unknown closing-reserve protocol")
    final_path = root / "reporting/final_case_finish/protocol.json"
    final_case = read(final_path, MAX_PROGRESS_BYTES) if final_path.exists() else {}
    if final_case:
        _require(final_case.get("version") == "plan19-phase3-fix8-final-case-v1"
                 and final_case.get("absolute_ceiling_hours") == 8.
                 and final_case.get("scientific_hard_stop_hours") == 7.9
                 and final_case.get("closeout_reserve_hours") == 8. - 7.9,
                 "unknown final-case completion protocol")
    supplementary = []
    media_directory = root / "reporting/media_runs"
    if media_directory.exists():
        _require(_safe(media_directory), "symlinked derived media directory")
        paths = list(media_directory.glob("*/COMPLETED"))
        _require(len(paths) <= MAX_UNITS, "derived media count bound exceeded")
        for marker in sorted(paths):
            value = read(marker.parent / "summary.json", MAX_PROGRESS_BYTES)
            _require(value.get("version") == "plan19-phase3-fix8-media-v1"
                     and value.get("operation") == "supplemental_media", "unknown derived media producer")
            _require(value.get("source_unit") in {u["path"] for u in units}, "derived media source is not sealed")
            for video in _rows(value.get("videos"), "derived videos"):
                _require(isinstance(video.get("path"), str), "derived video path required")
                path = Path(video["path"])
                _require(_safe(path) and path.resolve().is_relative_to(marker.parent.resolve()) and path.is_file(),
                         "missing/unsafe derived video")
            supplementary.append({"path": str(marker.parent.resolve()), "summary": value})
    return {"root": str(root.resolve()), "progress": progress, "units": units,
            "pending": pending, "complete": complete, "completed_trajectories": finished, "previews": previews,
            "references": references, "guidance_timing": timing, "schema_recovery": schema_recovery,
            "supplementary_media": supplementary, "closing_reserve": closing, "final_case_finish": final_case}


def write_guidance_timing(root):
    """Explicit postprocessing, not a notebook action: reduce saved JSON event logs once."""
    snapshot = load_report(root)
    directory = Path(root) / "reporting/guidance_timing"
    _require(_safe(directory) and not any((p / "COMPLETED").exists()
             for p in (Path(root), *Path(root).resolve().parents)), "invalid timing output")
    written = []
    for unit in snapshot["units"]:
        summary = unit["summary"]
        if summary["operation"] not in ("collection", "trajectory"):
            continue
        target = directory / (unit["name"] + ".json")
        summary_hash = hashlib.sha256(_read(Path(unit["path"]) / "summary.json", MAX_JSON_BYTES)).hexdigest()
        if target.exists():
            previous = _json(_read(target, MAX_PROGRESS_BYTES), target)
            _require(previous.get("source_summary_sha256") == summary_hash, "timing source changed")
            written.append(target)
            continue
        rows, inputs, byte_count = [], [], 0
        for episode in summary.get("episodes", []):
            source = episode.get("media_source", {})
            _require(isinstance(source, dict) and isinstance(source.get("path"), str), "cue source missing")
            path = Path(unit["path"]) / source["path"]
            _require(path.resolve().is_relative_to(Path(unit["path"]).resolve()), "cue source escapes unit")
            payload = _read(path, 128 * 1024 * 1024)
            byte_count += len(payload)
            _require(byte_count <= 1024 * 1024 * 1024, "cue source total bound exceeded")
            _require(hashlib.sha256(payload).hexdigest() == source.get("sha256"), "cue source changed")
            value = _json(payload, path)
            windows = _rows(value.get("episode", {}).get("coaching_windows", []), "coaching windows")
            delays = [w["cue_to_execution_s"] for w in windows if w.get("instructions")
                      and w.get("assessable") is True and _number(w.get("cue_to_execution_s"))]
            _require(all(v >= 0 for v in delays), "negative cue-to-execution delay")
            rows.append({"episode_id": episode.get("episode_id"), "n": episode.get("n", 0),
                         "delays_s": delays, "decisions": len(windows),
                         "enabled": sum(w.get("enabled") is True for w in windows)})
            inputs.append(source)
        value = {"version": VERSION, "schema_version": 1, "unit": unit["name"],
                 "source_summary_sha256": summary_hash, "media_sources": inputs,
                 "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rows": rows}
        directory.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
        _require(len(data) <= MAX_PROGRESS_BYTES, "timing output bound exceeded")
        fd, name = tempfile.mkstemp(prefix=".cue-timing-", dir=directory)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        written.append(target)
    return written


def verify_completed_artifacts(root, notebook=None):
    """Explicit closeout verification; never called by notebook rendering."""
    import tarfile

    from numerical_experiment.picar_head_rank.reuse import receipt, verify_file

    snapshot = load_report(root)
    _require(snapshot["complete"], "cannot verify an incomplete campaign as complete")
    for unit in _trajectories(snapshot):
        summary = unit["summary"]
        expected = {(environment, n) for environment in ENVIRONMENTS for n in (0, 256, 512, 768, 1024)}
        panels = summary["evaluations"]
        _require({(p["environment"], p["n"]) for p in panels} == expected, "assessment checkpoints differ")
        training_seeds = {e.get("seed") for e in summary.get("episodes", [])}
        for panel in panels:
            _require(len(panel["episodes"]) == (8 if panel["n"] == 1024 else 4), "assessment panel is incomplete")
            _require(not training_seeds.intersection(e.get("seed") for e in panel["episodes"]),
                     "training and held-out layouts overlap")
    root = Path(root).resolve()
    project = Path(__file__).resolve().parents[2]
    config = _json(_read(root / "orchestration/config.json", MAX_PROGRESS_BYTES), root)
    theory = project / "mathematical_overview.ipynb"
    _require(hashlib.sha256(_read(theory, MAX_HISTORY_BYTES)).hexdigest() == config["theory_sha256"],
             "theory notebook changed")
    for name, expected in config["sources"].items():
        path = project / name
        _require(path.resolve().is_relative_to(project), "source escapes project")
        _require(hashlib.sha256(_read(path, MAX_JSON_BYTES)).hexdigest() == expected,
                 "frozen numerical source changed: " + name)
    software = next(u for u in snapshot["units"] if u["summary"]["operation"] == "software")
    with tarfile.open(Path(software["path"]) / "sources.tar.gz", "r:gz") as archive:
        for name, expected in config["sources"].items():
            member = archive.getmember(name)
            _require(member.isfile() and member.size <= MAX_JSON_BYTES, "invalid archived producer")
            with archive.extractfile(member) as handle:
                _require(hashlib.sha256(handle.read(MAX_JSON_BYTES + 1)).hexdigest() == expected,
                         "archived numerical producer differs: " + name)
    checked = []
    for path in [root / "orchestration", *(Path(u["path"]) for u in snapshot["units"]),
                 *(Path(u["path"]) for u in snapshot.get("supplementary_media", []))]:
        identity = receipt(path)
        state = path / "transactions" / identity["commit_id"] / "state.pt"
        _require(identity["state"]["bytes"] <= 512 * 1024 * 1024, "checkpoint verification bound exceeded")
        verify_file(state, identity["state"])
        checked.append({"unit": str(path.relative_to(root)), "manifest_sha256": identity["manifest_sha256"]})
    media = set()
    for unit in snapshot["units"]:
        summary = unit["summary"]
        episodes = list(summary.get("episodes", []))
        episodes.extend(e for panel in summary.get("evaluations", []) for e in panel["episodes"])
        for episode in episodes:
            origin = _recording_origin(episode, unit, root)
            references = list(episode.get("videos") or [])
            if episode.get("media_source"):
                references.append(episode["media_source"])
            for reference in references:
                path = Path(reference["path"])
                path = path if path.is_absolute() else Path(origin["path"]) / path
                _require(_safe(path) and path.resolve().is_relative_to(root) and path.is_file(),
                         "missing/unsafe recording artifact")
                if reference.get("sha256"):
                    _require(hashlib.sha256(_read(path, 128 * 1024 * 1024)).hexdigest() == reference["sha256"],
                             "recording artifact changed")
                media.add(str(path.relative_to(root)))
    for unit in snapshot.get("supplementary_media", []):
        media_config = _json(_read(Path(unit["path"]) / "config.json", MAX_PROGRESS_BYTES), unit["path"])
        for name in ("producer", "renderer", "selector"):
            _require(hashlib.sha256(_read(Path(unit["path"]) / (name + ".py"), MAX_JSON_BYTES)).hexdigest()
                     == media_config[name + "_sha256"], "derived media producer changed")
        for reference in unit["summary"]["videos"]:
            path = Path(reference["path"])
            _require(_safe(path) and path.resolve().is_relative_to(Path(unit["path"]).resolve()),
                     "derived recording escapes its media unit")
            _require(hashlib.sha256(_read(path, 128 * 1024 * 1024)).hexdigest() == reference["sha256"],
                     "derived recording changed")
            media.add(str(path.relative_to(root)))
    history = _json(_read(root / "history.ipynb", MAX_HISTORY_BYTES), root)
    book = _json(_read(Path(notebook or DEFAULT_NOTEBOOK), MAX_HISTORY_BYTES), root)
    original = [c for c in history["cells"] if not c.get("metadata", {}).get(_TAG)]
    retained = [c for c in book["cells"] if not c.get("metadata", {}).get(_TAG)]
    _require(original == retained, "historical notebook cells differ")
    import nbformat

    nbformat.validate(copy.deepcopy(book))
    closing = {}
    for name in ("closing_reserve", "final_case_finish"):
        allocation = snapshot.get(name, {})
        if allocation:
            _require(hashlib.sha256(_read(root / "reporting" / name / "producer.py", MAX_JSON_BYTES)).hexdigest()
                     == allocation["wrapper_sha256"], "closing-reserve producer changed")
            _require(hashlib.sha256(json.dumps(config["sources"], sort_keys=True).encode()).hexdigest()
                     == allocation["scientific_sources_sha256"], "closing-reserve scientific identity differs")
            closing = allocation
    return {"version": VERSION, "schema_version": 1, "passed": True, "sealed_payloads": checked,
            "frozen_numerical_sources": len(config["sources"]), "theory_unchanged": True,
            "historical_cells_unchanged": len(original), "checked_media_artifacts": len(media),
            "closeout_reserve_hours": closing.get("closeout_reserve_hours", .5),
            "report_producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def write_reference_context(root, sources):
    """Snapshot explicit sealed historical endpoints without changing their producers."""
    root = Path(root)
    _require(not any((p / "COMPLETED").exists() for p in (root, *root.resolve().parents)),
             "reference output cannot be inside a completed unit")
    _require(len(sources) <= 8, "historical reference count bound exceeded")
    rows, provenance = [], []
    for label, source in sources:
        source = Path(source)
        _require((source / "COMPLETED").is_file() and _safe(source / "COMPLETED"),
                 "historical source must be sealed")
        payload = _read(source / "summary.json", MAX_JSON_BYTES)
        summary = _json(payload, source)
        settings = summary.get("settings", {})
        _require(summary.get("operation") == "trajectory" and settings.get("phase") == "confirmation",
                 "reference must be a confirmation trajectory")
        total = settings.get("total")
        _require(_count(total) and total > 0 and summary.get("n", -1) >= total,
                 "historical trajectory must be complete")
        provenance.append({"label": label, "source": str(source.resolve()),
                           "summary_sha256": hashlib.sha256(payload).hexdigest(),
                           "version": summary.get("version"), "settings": settings})
        for environment in ENVIRONMENTS:
            panels = [p for p in summary.get("evaluations", [])
                      if p.get("n") == total and p.get("environment") == environment]
            _require(len(panels) == 1, "historical endpoint panel missing or ambiguous")
            episodes = _rows(panels[0].get("episodes"), "historical episodes")
            _require(bool(episodes), "historical endpoint is empty")
            for episode in episodes:
                _episode(episode, heldout=True)
            rows.append({"Reference": label, "Stream": settings.get("seed"), "Environment": environment,
                         "Successes": sum(e["success"] for e in episodes), "Episodes": len(episodes),
                         "Mean task return": _mean([_task(e) for e in episodes])})
    value = {"version": VERSION, "schema_version": 1, "provenance": "historical-descriptive-only",
             "note": "Different initialization, stream and evaluation layouts; not matched controls.",
             "rows": rows, "sources": provenance}
    target = root / "reference_context.json"
    _require(_safe(target) and target.parent.is_dir(), "invalid reference output")
    data = (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    if target.exists():
        _require(_read(target, MAX_JSON_BYTES) == data, "reference context is immutable")
        return target
    fd, name = tempfile.mkstemp(prefix=".reference-context-", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def progress_outputs(snapshot):
    progress = snapshot["progress"]
    active = progress.get("active_progress", {})
    forecast = progress.get("forecast", {})
    if isinstance(forecast, dict):
        hours = forecast.get("remaining_hours")
        forecast = ("--".join(_shown(v) for v in hours) + " h" if isinstance(hours, list) and len(hours) == 2
                    else _shown(hours) + " h" if _number(hours) else forecast.get("reason", "Unavailable"))
    seconds = progress.get("charged_seconds")
    fitting = active.get("epoch") is not None
    items_label = ("Current unit records" if str(progress.get("stage", "")).partition(" ")[0]
                   in ("distillation_features", "features", "initial_archive") else "Current acquisitions")
    row = {"Status": progress.get("status", "Not started / incomplete"),
           "Stage": progress.get("stage", "Not started"),
           "Units": f"{progress.get('completed_units', len(snapshot['units']))} / {progress.get('planned_units', '?')}",
           "Trajectories": f"{snapshot['completed_trajectories']} / 2 sealed",
           items_label: (f"{_shown(active.get('n'))} / {_shown(active.get('total', 1024))}"
                         if active.get("n") is not None and not fitting else None),
           "Fitting epoch": f"{_shown(active['epoch'])} / {_shown(active.get('total'))}" if fitting else None,
           "Charged hours": seconds / 3600 if _number(seconds) else None,
           "Ceiling": f"{_shown(progress.get('max_hours', 8))} h",
           "Budget remaining (h)": max(0., progress.get("max_hours", 8) - seconds / 3600) if _number(seconds) else None,
           "Preparation": f"{_shown(progress.get('preparation_budget_h', 2.75))} h allowance",
           "Protected learning": f"{_shown(progress.get('protected_learning_h', 4.75))} h reserved",
           "Stage-start forecast": forecast,
           "Pause": progress.get("pause_reason", progress.get("pause_status"))}
    return [_table([{k: v for k, v in row.items() if v is not None}], "Fix 8 Progress",
                   "Operational preview, not scientific evidence. The forecast is frozen at the latest stage boundary, not a live countdown. "
                   f"{len(snapshot['units'])} sealed; {len(snapshot['pending'])} incomplete units. "
                   + ("Completed." if snapshot["complete"] else "Provisional / incomplete."))]


def _mean(values):
    values = [v for v in values if _number(v)]
    return sum(values) / len(values) if values else None


def _trajectories(snapshot):
    return [u for u in snapshot["units"] if u["summary"]["operation"] == "trajectory"]


def _stream_name(settings):
    index = settings.get("index")
    return "G" + str(index + 1) if type(index) is int else "G seed " + str(settings["seed"])


def _layout_id(episode):
    return episode.get("seed", episode.get("layout_seed", episode.get("episode_id")))


def _common_episodes(summary, panel):
    baseline = next((p for p in summary.get("evaluations", [])
                     if p.get("n", 0) == 0 and p["environment"] == panel["environment"]), None)
    if baseline is None or len(baseline["episodes"]) < 4:
        return []
    identities = [_layout_id(e) for e in baseline["episodes"][:4]]
    if any(i is None for i in identities) or len(set(identities)) != 4:
        return []
    lookup = {_layout_id(e): e for e in panel["episodes"]}
    if len(lookup) != len(panel["episodes"]) or not all(i in lookup for i in identities):
        return []
    return [lookup[i] for i in identities]


def evaluation_rows(snapshot):
    """Common-four longitudinal panels; full endpoint denominators stay separate."""
    rows = []
    for unit in _trajectories(snapshot):
        summary = unit["summary"]
        for panel in sorted(summary.get("evaluations", []), key=lambda p: (p.get("n", 0), p["environment"])):
            episodes = _common_episodes(summary, panel)
            if not episodes:
                continue
            rows.append({"Unit": unit["name"], "Seed": summary["settings"]["seed"],
                         "Environment": panel["environment"], "n": panel.get("n", 0),
                         "acquired_count": panel.get("acquired_count", panel.get("n", 0)),
                         "task_return": _mean([_task(e) for e in episodes]),
                         "success": sum(e["success"] for e in episodes) / len(episodes), "episodes": len(episodes)})
    return rows


def endpoint_rows(snapshot):
    rows, curves = [], evaluation_rows(snapshot)
    for unit in _trajectories(snapshot):
        summary, settings = unit["summary"], unit["summary"]["settings"]
        for environment in ENVIRONMENTS:
            panel = next((p for p in summary.get("evaluations", [])
                          if p["environment"] == environment and p.get("n") == _total(summary)), None)
            if panel is None:
                continue
            episodes = panel["episodes"]
            points = sorted([r for r in curves if r["Unit"] == unit["name"] and r["Environment"] == environment],
                            key=lambda r: r["n"])
            expected = [round(_total(summary) * f) for f in (0, .25, .5, .75, 1)]
            auc = None
            if [p["n"] for p in points] == expected and all(b["acquired_count"] > a["acquired_count"]
                                                               for a, b in zip(points, points[1:])):
                auc = sum((a["task_return"] + b["task_return"]) * .5 * (b["acquired_count"] - a["acquired_count"])
                          for a, b in zip(points, points[1:])) / (points[-1]["acquired_count"] - points[0]["acquired_count"])
            delta = (points[-1]["task_return"] - points[0]["task_return"] if points and points[0]["n"] == 0
                     and points[-1]["n"] == _total(summary) else None)
            rows.append({"Stream": settings["seed"], "Environment": environment,
                         "Successes / episodes": f"{sum(e['success'] for e in episodes)} / {len(episodes)}",
                         "Mean task return": _mean([_task(e) for e in episodes]),
                         "Collisions": sum(e.get("collision", e.get("end_reason") in ("collision", "wall_collision", "barrier_collision"))
                                           for e in episodes),
                         "Change from own n=0 (common four)": delta, "Budget-averaged return (common four)": auc,
                         "Acquired": summary["n"], "Active hours": summary.get("active_seconds", 0) / 3600})
    return rows


def _preview_outputs(snapshot):
    """Operational aggregates can be partial panels, never independent evidence."""
    active = snapshot["progress"].get("active_progress", {})
    active_name = Path(snapshot["progress"].get("active_unit") or "active unit").name
    previews = [{"name": active_name, "progress": active}] if active else snapshot.get("previews", [])
    if not previews:
        return []
    note = ("Provisional active-unit preview: panels may be partial and have changing denominators. "
            "Saved progress only, excluded from sealed curves, endpoint statistics and conclusions.")
    rows, panels = [], []
    for preview in previews:
        progress = preview["progress"]
        fit = progress.get("latest_fit") or {}
        episode = progress.get("latest_episode") or {}
        rows.append({"Unit": preview["name"], "Stage": progress.get("stage"),
                     "Acquisitions": progress.get("n"), "Target": progress.get("total"),
                     "Training episodes": progress.get("episodes"), "Latest data NLL": fit.get("data_nll"),
                     "Latest training return": _task(episode)})
        for panel in _rows(progress.get("evaluation_preview", []), "evaluation_preview"):
            _require(panel.get("environment") in ENVIRONMENTS and _count(panel.get("n"))
                     and _count(panel.get("episodes")), "invalid provisional panel")
            _require(all(panel.get(key) is None or _number(panel[key]) for key in ("success", "raw_return")),
                     "invalid provisional outcomes")
            if panel["episodes"]:
                panels.append({**panel, "unit": preview["name"]})
    outputs = [_table(rows, "Provisional Active Unit", note)]
    if str(snapshot["progress"].get("stage", "")).partition(" ")[0] == "distillation":
        curves = _rows(active.get("curves", []), "provisional fitting curves")
        if curves:
            from matplotlib.figure import Figure

            figure = Figure(figsize=(7, 2.3), layout="constrained")
            axis = figure.subplots()
            for group in ("original", "new"):
                points = [(r.get("epoch"), _metric(r, "validation", group)) for r in curves]
                points = [(x, y) for x, y in points if _number(x) and _number(y)]
                if points:
                    axis.plot([p[0] for p in points], [p[1] for p in points], label=group)
            axis.set(title="Provisional distillation validation KL", xlabel="Fitting pass", ylabel="Validation KL")
            axis.grid(alpha=.2)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=7)
            outputs.append(_figure(figure, note + " Ongoing fitting diagnostics, not held-out navigation performance."))
    if not panels:
        return outputs
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 2.6), layout="constrained")
    axes = figure.subplots(1, 2)
    for axis, field, title in zip(axes, ("raw_return", "success"), ("Provisional unassisted task return", "Provisional success")):
        for environment in ENVIRONMENTS:
            for name in dict.fromkeys(p["unit"] for p in panels):
                points = sorted([p for p in panels if p["environment"] == environment and p["unit"] == name], key=lambda p: p["n"])
                if points:
                    axis.plot([p["n"] for p in points], [p.get(field) if p.get(field) is not None else math.nan for p in points],
                              linestyle="--", marker="o", markersize=3, label=environment + " / " + name)
                    if field == "success":
                        for p in points:
                            if _number(p.get(field)):
                                axis.annotate(f"{p['episodes']} ep", (p["n"], p[field]), xytext=(0, 5),
                                              textcoords="offset points", fontsize=6)
        axis.set(title=title, xlabel="Nominal online acquisitions n (progress preview)")
        axis.axvline(768, color="gray", linestyle=":", linewidth=.7)
        axis.grid(alpha=.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=5)
    axes[1].set_ylim(-.05, 1.12)
    outputs.append(_figure(figure, note + " Dashed curves include partial saved panels; episode counts are annotated. "
                           "Nominal checkpoints are used because previews do not record actual panel acquisition counts."))
    return outputs


def schedule_outputs():
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 2.5), layout="constrained")
    axis = figure.subplots()
    acquisitions = list(range(0, 1025, 8))

    def smooth(z):
        z = min(1., max(0., z))
        return 6*z**5 - 15*z**4 + 10*z**3

    axis.plot(acquisitions, [.5 * (1 - smooth((n/1024 - .125)/.625)) for n in acquisitions], label="Guidance probability")
    axis.plot(acquisitions, [smooth((n/1024 - .125)/.75) for n in acquisitions], label="Difficulty d", color="#bc4a55")
    axis.axvline(768, color="gray", linestyle=":", label="No new cues from n=768")
    axis.set(xlabel="Unique online acquisitions n (initialization clock reset)", ylabel="Probability / difficulty",
             xlim=(0, 1024), ylim=(-.03, 1.05), xticks=[0, 128, 256, 512, 768, 896, 1024])
    axis.legend(fontsize=7, ncol=2)
    axis.grid(alpha=.2)
    return [_figure(figure, "Stationary initial-A collection: p=.5 per action. Online schedule, not measured evidence: "
                    "availability fades to zero at n=768; moderate-A difficulty reaches d=1 at n=896. "
                    "Delayed pre-cutoff commands remain coached; the final quarter receives no new cues.")]


def _learning_outputs(snapshot):
    rows = evaluation_rows(snapshot)
    if not rows:
        return [_html("<p>No sealed repeated-layout learning panels yet.</p>", "No sealed repeated-layout learning panels yet.")]
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.8), layout="constrained")
    axes = figure.subplots(2, 2)
    for i, environment in enumerate(ENVIRONMENTS):
        for j, metric in enumerate(("task_return", "success")):
            axis = axes[i, j]
            for unit in _trajectories(snapshot):
                points = [r for r in rows if r["Unit"] == unit["name"] and r["Environment"] == environment]
                if points:
                    axis.plot([r["acquired_count"] for r in points], [r[metric] for r in points], marker=".",
                              linewidth=1, label=_stream_name(unit["summary"]["settings"]))
            for n in sorted({r["n"] for r in rows if r["Environment"] == environment}):
                points = [r for r in rows if r["Environment"] == environment and r["n"] == n]
                # Do not label a single available stream as the two-stream mean.
                if len(points) == 2:
                    axis.plot(_mean([r["acquired_count"] for r in points]), _mean([r[metric] for r in points]),
                              marker="D", color="black", markersize=4, label="Two-stream mean" if n == 0 else None)
            axis.axvline(768, color="gray", linestyle=":", linewidth=.8)
            axis.set(title=environment + (" task return" if j == 0 else " success"), xlabel="Unique online acquisitions")
            if j:
                axis.set_ylim(-.05, 1.05)
            axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=6)
    return [_figure(figure, "Unassisted assessments: the same first four held-out layouts at each nominal checkpoint; "
                    "x records actual acquisitions, including natural episode overshoot. Each stream is visible; black diamonds "
                    "are equal-weight means only where both streams exist. Endpoint tables use all eight layouts. "
                    "Two streams share one initialization; checkpoints and frames are not independent replicas.")]


def _initialization_outputs(snapshot):
    units = [u for u in snapshot["units"] if u["summary"]["operation"] == "distillation"]
    if not units:
        return []
    from matplotlib.figure import Figure

    outputs = []
    for unit in units:
        summary = unit["summary"]
        curves = sorted(summary["curves"], key=lambda row: row["epoch"])
        figure = Figure(figsize=(8, 2.5), layout="constrained")
        axes = figure.subplots(1, 3)
        for axis, groups, metric, title in zip(axes, (("original", "new"), ("new_left", "new_right", "new_straight"),
                                                   ("new_left", "new_right", "new_straight")),
                                               ("kl", "kl", "agreement"),
                                               ("Original / new validation", "Directional validation KL", "Directional agreement")):
            for group in groups:
                values = [_metric(row, "validation", group, metric) for row in curves]
                if any(v is not None for v in values):
                    axis.plot([r["epoch"] for r in curves], [v if v is not None else math.nan for v in values], label=group)
            accepted = next((u["summary"].get("selected_epoch") for u in reversed(snapshot["units"])
                             if u["summary"]["operation"] == "selection"), summary.get("selected_epoch"))
            if _number(accepted):
                axis.axvline(accepted, color="gray", linestyle=":")
            axis.set(title=title, xlabel="Epoch, including zero")
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=6)
            axis.grid(alpha=.2)
        outputs.append(_figure(figure, unit["name"] + ": KL(q || student) and action agreement measure imitation fidelity, "
                               "not navigation. Original/new validation stays separate; dotted line is the selected epoch. "
                               "Missing breakdowns are unavailable, not zero. Development capability selects before fresh assessment."))
    return outputs


def _diagnostic_outputs(snapshot):
    trajectories = _trajectories(snapshot)
    if not trajectories:
        return []
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.8), layout="constrained")
    axes = figure.subplots(2, 2)
    for unit in trajectories:
        summary = unit["summary"]
        label = _stream_name(summary["settings"])
        sources = ((summary.get("episodes", []), lambda r: _task(r), axes[0, 0], " training return"),
                   (summary.get("metrics", []), lambda r: r.get("data_nll"), axes[0, 1], " data NLL"),
                   (summary.get("action_metrics", []), lambda r: r.get("mean_abs_steering_deg"), axes[1, 1], " steering deg"),
                   (summary.get("action_metrics", []), lambda r: r.get("measured_yaw_change_deg"), axes[1, 1], " yaw deg"))
        for rows, metric, axis, suffix in sources:
            points = [(r["n"], metric(r)) for r in rows if _number(r.get("n")) and _number(metric(r))
                      and r.get("complete_history", True)]
            if points:
                points.sort()
                axis.plot([p[0] for p in points], [p[1] for p in points], linewidth=1, label=label + suffix)
        for field, suffix in (("enabled", " enabled/decisions"), ("cues", " delivered/decisions")):
            points = [(r["n"], r[field]/r.get("decisions", r.get("windows", 0)))
                      for r in summary.get("coaching_metrics", []) if _number(r.get("n")) and _number(r.get(field))
                      and _number(r.get("decisions", r.get("windows"))) and r.get("decisions", r.get("windows")) > 0]
            if points:
                axes[1, 0].plot([p[0] for p in points], [p[1] for p in points], marker=".", label=label + suffix)
    n = list(range(0, 1025, 8))
    z = [min(1., max(0., (x/1024 - .125)/.625)) for x in n]
    axes[1, 0].plot(n, [.5*(1 - (6*x**5-15*x**4+10*x**3)) for x in z], color="black", linestyle="--", label="Prescribed p")
    for axis, title in zip(axes.flat, ("Training task return", "Training data NLL", "Guidance availability / delivery", "Executed steering / yaw")):
        axis.set(title=title, xlabel="Unique online acquisitions")
        axis.axvline(768, color="gray", linestyle=":", linewidth=.7)
        axis.grid(alpha=.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=5)
    return [_figure(figure, "Training uses exploration, fading guidance and a changing distribution. Replay exposures are not "
                    "new observations. Data NLL uses own frozen-reference AWAC/TD targets, not a common navigation score; "
                    "held-out NLL is shown only when its targets are explicitly recorded. Enabled and delivered fractions "
                    "have policy decisions as denominator. Steering/yaw are execution diagnostics, not skill estimates.")]


def _scalar_diagnostics(snapshot):
    counts, fishers, regularization, timing = [], [], [], []
    for unit in snapshot["units"]:
        summary, operation = unit["summary"], unit["summary"]["operation"]
        if operation == "collection":
            episodes = summary.get("episodes", [])
            actions = summary.get("teacher_action_counts", {})
            counts.append({"Unit": unit["name"], "Captures": summary.get("captures", summary.get("n")),
                           "Usable histories": summary.get("records"), "Episodes": len(episodes),
                           "Successes": sum(e["success"] for e in episodes),
                           "Left / right / forward": " / ".join(str(actions.get(str(i), 0)) for i in (0, 1, 2))})
        if operation == "initial_archive":
            fishers.append({"Unit": unit["name"], "Unique training histories": summary.get("raw_sum_count"),
                            "Initial pi decay used": summary.get("initial_pi_used"),
                            "Diagonal relative error": summary.get("diagonal_relative_error")})
            allocation = summary.get("allocation", {})
            if isinstance(allocation, dict):
                for block, row in allocation.items():
                    if isinstance(row, dict):
                        fishers.append({"Unit": unit["name"], "Block": block, "Trace": row.get("trace"),
                            "Correlated trace fraction": row.get("correlated_trace_fraction", row.get("low_rank_fraction"))})
        if operation == "trajectory":
            metrics = summary.get("metrics", [])
            regularization.append({"Stream": _stream_name(summary["settings"]), "Retired online": summary.get("retired"),
                "Post-step EWC": _mean([r.get("post_step_ewc") for r in metrics]),
                "FD before final inner step": _mean([(r.get("inner") or [r])[-1].get("fd") for r in metrics])})
        if operation in ("collection", "trajectory"):
            coaching = summary.get("coaching_metrics", [])
            delays = [next((r.get(key) for key in ("mean_cue_to_execution_s", "cue_to_execution_s", "cue_to_execution_delay_s")
                            if _number(r.get(key))), None) for r in coaching]
            reduced = next((v for v in snapshot.get("guidance_timing", []) if v["unit"] == unit["name"]), None)
            measured = sorted(v for r in reduced["rows"] for v in r["delays_s"]) if reduced else []
            timing.append({"Source": ("Teacher collection" if operation == "collection"
                                      else _stream_name(summary["settings"])),
                           "Mean cue-to-execution seconds": _mean(measured) if measured else _mean(delays),
                           "95th percentile seconds": measured[math.ceil(.95 * len(measured)) - 1] if measured else None,
                           "Measured coached decisions": len(measured) if reduced else None})
    outputs = []
    for rows, title, note in ((counts, "Collection Counts", "Captures are dependent observations, not fitting exposures."),
                              (fishers, "Initial Fisher / Counts", "Joint-likelihood rank-64-plus-diagonal summaries only; no factors loaded."),
                              (regularization, "Regularization Contributions", "EWC is measured after the accepted update; FD before its final inner step. Initialization is not retired online evidence.")):
        if rows:
            outputs.append(_collapsed([_table(rows, title, note)], title))
    if timing:
        outputs.append(_table(timing, "Guidance Timing", "Unavailable timing is not zero latency. Exact cue ownership, status, "
                              "decision and execution times remain in linked recordings / compact event logs."))
    return outputs


def _difficulty(episode, panel=None, collection=False):
    if panel is not None:
        return "initial" if panel["environment"] == "initial_A" else "final"
    if collection:
        return "initial"
    value = episode.get("difficulty_start", episode.get("start_difficulty", episode.get("difficulty")))
    if not _number(value):
        value = episode.get("layout", {}).get("curriculum", {}).get("difficulty")
    if _number(value):
        return next((name for lo, hi, name in ((0, .1, "initial"), (.4, .6, "medium"), (.9, 1, "final"))
                     if lo <= value <= hi), None)
    return None


def _clips(snapshot):
    clips = []
    supplements = {(v["summary"]["source_unit"], v["summary"]["episode_id"]): v["summary"]
                   for v in snapshot.get("supplementary_media", [])}
    for unit in snapshot["units"]:
        summary, settings = unit["summary"], unit["summary"]["settings"]
        if settings.get("condition") != "G" or summary["operation"] not in {"collection", "trajectory", "development"}:
            continue
        collection = summary["operation"] == "collection"
        sources = [(None, e) for e in summary.get("episodes", [])] if collection or summary["operation"] == "trajectory" else []
        sources += [(p, e) for p in summary.get("evaluations", []) for e in p["episodes"]]
        for index, (panel, episode) in enumerate(sources):
            extra = supplements.get((unit["path"], episode.get("episode_id")))
            if extra is not None and not episode.get("videos"):
                _require(extra["source_sha256"] == episode.get("media_source", {}).get("sha256"),
                         "derived media source identity differs")
                episode = {**episode, "videos": extra["videos"], "derived_media": True}
            provenance = "unassisted assessment" if panel is not None else "teacher collection" if collection else "student training"
            clips.append({"unit": unit, "episode": episode, "panel": panel, "provenance": provenance,
                          "difficulty": _difficulty(episode, panel, collection), "index": index})
    return sorted(clips, key=lambda c: (c["unit"]["summary"]["settings"].get("seed")
                                       if _count(c["unit"]["summary"]["settings"].get("seed")) else -1,
                                       c["episode"].get("n") or 0, c["unit"]["name"], c["index"]))


def _link(path, unit, directory, label):
    path = Path(path)
    path = path if path.is_absolute() else Path(unit["path"]) / path
    if not _safe(path) or not path.is_file():
        return ""
    href = quote(os.path.relpath(path, directory), safe="/.")
    return '<a href="' + html.escape(href, quote=True) + '">' + html.escape(label) + '</a>'


def _recording_origin(episode, unit, root):
    source = episode.get("reused_from_unit")
    if source is None:
        return unit
    path = Path(source)
    _require(_safe(path) and path.resolve().is_relative_to(Path(root).resolve() / "units")
             and (path / "COMPLETED").is_file(), "reused recording origin must be a sealed unit in this campaign")
    return {"path": str(path)}


def _corrective(clip):
    episode = clip["episode"]
    if clip["panel"] is not None:
        return False
    if episode.get("corrective_example") is True:
        return True
    for event in episode.get("coaching_timeline", episode.get("coaching_events", [])):
        text = str(event.get("maneuver", "")) + " " + str(event.get("text", "")) + " " + str(event.get("reason", ""))
        delivered = event.get("delivered") is True or event.get("status", event.get("event", event.get("kind"))) in ("issued", "delivered", "active")
        if delivered and any(word in text.lower() for word in ("left", "right", "barrier", "steer_", "turn_")):
            return True
    return False


def recording_outputs(snapshot, notebook_directory):
    """Link saved recordings in bounded outcome groups; never open media files."""
    clips = _clips(snapshot)
    markup = ["<h4>Inspect Guidance</h4><p>First up to three outcomes per applicable group, in saved seed/episode order. "
              "Selected examples are descriptive, not success-rate estimates. Final means moderate A, not B. "
              "Recordings carry cue text/status and execution-bound overlays; delayed reward annotations are retrospective.</p>"]
    plain = ["Inspect Guidance", "Selected examples are descriptive, not success-rate estimates."]
    rendered = {}
    active = snapshot["progress"].get("active_progress", {})
    latest = active.get("latest_episode")
    active_path = snapshot["progress"].get("active_unit")
    if isinstance(latest, dict) and active_path and latest.get("videos"):
        unit = {"path": active_path}
        links = [_link(v["path"], unit, notebook_directory, "Watch latest completed episode")
                 for v in latest["videos"] if isinstance(v, dict) and isinstance(v.get("path"), str)]
        links = [link for link in links if link]
        if links:
            label = ("Latest completed episode in the active unit: "
                     + str(latest.get("episode_id", "unrecorded"))
                     + "; n=" + _shown(latest.get("n"))
                     + "; outcome=" + ("success" if latest.get("success") else "failure"))
            markup.append("<p><strong>Provisional live recording</strong>: " + html.escape(label)
                          + ". The unit is still running; this is an operational preview.</p><p>"
                          + "; ".join(links) + "</p>")
            plain.append("Provisional live recording: " + label)
    elif active_path:
        directory = Path(active_path)
        if (_safe(directory) and directory.resolve().is_relative_to(Path(snapshot["root"]) / "units")
                and not (directory / "COMPLETED").exists()):
            receipts = sorted((directory / "coaching_media").glob("*.video.json"))
            _require(len(receipts) <= 200, "live recording receipt bound exceeded")
            saved = [_json(_read(p, 128 * 1024), p) for p in receipts]
            saved.sort(key=lambda v: (v.get("checkpoint", 0), str(v.get("episode_id", ""))))
            lines = []
            for meta in saved[-3:]:
                if not isinstance(meta.get("path"), str):
                    continue
                label = (str(meta.get("episode_id", "recording")) + "; n=" + _shown(meta.get("checkpoint"))
                         + "; " + str(meta.get("selection", "selected example")))
                link = _link(meta["path"], {"path": active_path}, notebook_directory, label)
                if link:
                    lines.append("<li>" + link + "</li>")
            if lines:
                markup.append("<details open><summary>Provisional live recordings</summary><p>"
                              "Selected completed recordings from the active unit; outcomes are not sealed results."
                              "</p><ul>" + "".join(lines) + "</ul></details>")
                plain.append("Provisional live recordings from the active unit: " + str(len(lines)))

    def render(clip):
        identity = (clip["unit"]["path"], clip["provenance"], clip["index"])
        if identity in rendered:
            return '<li><a href="#' + rendered[identity] + '">Same recording (shown above)</a></li>'
        anchor = "fix8-clip-" + str(len(rendered))
        rendered[identity] = anchor
        episode, panel = clip["episode"], clip["panel"]
        origin = _recording_origin(episode, clip["unit"], snapshot["root"])
        start = episode.get("difficulty_start", episode.get("start_difficulty", episode.get("difficulty")))
        end = episode.get("difficulty_end", episode.get("end_difficulty", start))
        if panel is not None:
            start = end = 0. if panel["environment"] == "initial_A" else 1.
        elif clip["provenance"] == "teacher collection" and start is None:
            start = end = 0.
        status = "unassisted assessment" if panel is not None else episode.get("guidance_status", "see saved cue timeline")
        caption = (f"seed={clip['unit']['summary']['settings'].get('seed')}; layout={_layout_id(episode)}; "
                   f"episode={episode.get('episode_id', clip['index'])}; n={panel.get('n', 0) if panel else episode.get('n')}; "
                   f"difficulty={_shown(start)} to {_shown(end)}; {status}")
        if episode.get("reused_from_unit"):
            caption += "; shared initialization assessment, reused by receipt"
        if episode.get("derived_media"):
            caption += "; rendered from saved episode, no new trial"
        links = [_link(v["path"], origin, notebook_directory, "camera + top-down (cue text/status)")
                 for v in episode.get("videos") or []]
        media_source = episode.get("media_source", episode.get("recording_source"))
        if isinstance(media_source, dict) and media_source.get("path"):
            links.append(_link(media_source["path"], origin, notebook_directory, "compact actions / cue provenance"))
        links = [link for link in links if link]
        cue = episode.get("cue_text", episode.get("instruction_text"))
        plain.append(caption + ("; cue=" + str(cue) if cue else ""))
        return ('<li id="' + anchor + '" style="overflow-wrap:anywhere">' + html.escape(caption)
                + ("; cue: " + html.escape(str(cue)) if cue else "") + ": "
                + ("; ".join(links) or "Missing recording; no media generated by this report.") + "</li>")

    for provenance in PROVENANCES:
        markup.append("<details><summary>" + provenance + "</summary><details><summary>G</summary>")
        difficulties = ("initial",) if provenance == "teacher collection" else ("initial", "final") if provenance == "unassisted assessment" else DIFFICULTIES
        for difficulty in difficulties:
            markup.append("<details><summary>" + difficulty + "</summary>")
            for success, label in ((True, "success"), (False, "failure")):
                candidates = [c for c in clips if c["provenance"] == provenance and c["difficulty"] == difficulty
                              and c["episode"]["success"] is success]
                selected = candidates[:3]
                note = f"{label}: {len(selected)} selected / {len(candidates)} observed"
                markup.append("<details><summary>" + note + "</summary><ul>")
                markup.extend(render(c) for c in selected)
                markup.append("</ul>" + ("<p>No observed " + label + " episodes in sealed units.</p>" if not candidates else "") + "</details>")
                plain.append(provenance + " / G / " + difficulty + " / " + note)
            markup.append("</details>")
        markup.append("</details></details>")
    for title, selected in (("First Steering / Barrier Corrections", [c for c in clips if _corrective(c)][:3]),
                            ("Preselected Regardless Of Outcome", [c for c in clips if c["episode"].get("preselected") is True
                              or any(v.get("selection") == "preselected" for v in c["episode"].get("videos") or [])][:3])):
        markup.append("<details><summary>" + title + "</summary><ul>")
        markup.extend(render(c) for c in selected)
        markup.append("</ul>" + ("<p>No saved examples yet.</p>" if not selected else "") + "</details>")
        plain.append(title + f": {len(selected)} selected")
    return [_html("".join(markup), "\n".join(plain))]


def _beside(outputs, gallery):
    panels = []
    for output in outputs:
        data = output["data"]
        if "image/png" in data:
            panels.append('<figure style="margin:0"><img style="width:100%;height:auto" src="data:image/png;base64,'
                          + data["image/png"] + '"/><figcaption>' + html.escape(data.get("text/plain", "")) + '</figcaption></figure>')
        else:
            panels.append(data.get("text/html", ""))
    return _html('<div style="display:flex;flex-wrap:wrap;gap:18px;align-items:flex-start">'
                 '<div style="flex:2 1 480px;min-width:0">' + "".join(panels) + '</div>'
                 '<aside style="flex:1 1 300px;min-width:0;overflow-wrap:anywhere">'
                 + gallery[0]["data"]["text/html"] + '</aside></div>',
                 "\n".join(o["data"].get("text/plain", "") for o in outputs + gallery))


def result_outputs(snapshot, notebook_directory=None):
    directory = Path(notebook_directory or Path.cwd())
    outputs = schedule_outputs()
    development = []
    for unit in snapshot["units"]:
        summary, settings = unit["summary"], unit["summary"]["settings"]
        if summary["operation"] == "coach_geometry":
            groups = defaultdict(list)
            for row in _rows(summary.get("rows", []), "geometry.rows"):
                groups[(row.get("controller", "unspecified"), row.get("probability"))].append(row)
            for (controller, probability), rows in groups.items():
                development.append({"Unit": unit["name"], "Check": "Geometric execution (diagnostic only)",
                    "Controller": controller, "Availability": probability,
                    "Successes / episodes": f"{sum(r.get('success') is True for r in rows)} / {len(rows)}",
                    "Collisions": sum(r.get("collision") is True for r in rows), "Task reward": "Not scored"})
            continue
        if summary["operation"] == "teacher_diagnostic":
            episodes = summary.get("episodes", []) or [e for p in summary.get("evaluations", []) for e in p["episodes"]]
            development.append({"Check": "Frozen Qwen interpretation (trial " + str(settings.get("index", 0) + 1) + ")",
                "Successes / episodes": f"{sum(e['success'] for e in episodes)} / {len(episodes)}",
                "Mean task return": _mean([_task(e) for e in episodes])})
        if summary["operation"] == "development":
            for panel in summary.get("evaluations", []):
                episodes = panel["episodes"]
                development.append({"Check": "Unassisted development: " + panel["environment"].replace("_", " "),
                    "Successes / episodes": f"{sum(e['success'] for e in episodes)} / {len(episodes)}",
                    "Mean task return": _mean([_task(e) for e in episodes])})
        if summary["operation"] == "collection":
            episodes = summary.get("episodes", [])
            development.append({"Check": "Frozen Qwen guided collection",
                "Successes / episodes": f"{sum(e['success'] for e in episodes)} / {len(episodes)}",
                "Mean task return": _mean([_task(e) for e in episodes])})
    if development:
        compact = []
        for row in development:
            label = row["Check"]
            if "Controller" in row:
                label = str(row["Controller"]).replace("_", " ") + " geometry; p=" + _shown(row["Availability"])
            compact.append({"Check": label, "Successes / episodes": row["Successes / episodes"],
                            "Mean task return": row.get("Mean task return", "Not scored"),
                            "Collisions": row.get("Collisions")})
        outputs.append(_table(compact, "Coach Development / Retained Capability",
                              "Geometric diagnostics are not demonstrations or task-reward replacements. Development is not fresh assessment."))
    selections = [u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "selection"]
    if selections:
        outputs.append(_table([{"Accepted epoch": s.get("selected_epoch"), "Epoch-zero fallback": s.get("epoch_zero_fallback"),
                                "Decision": s.get("reason")} for s in selections], "Initialization Selection",
                              "Epoch zero preserves the incumbent; low imitation KL alone does not establish retained capability."))
    outputs += _initialization_outputs(snapshot)
    outputs.append(_beside(_preview_outputs(snapshot) + _learning_outputs(snapshot) + _diagnostic_outputs(snapshot),
                           recording_outputs(snapshot, directory)))
    outputs += _scalar_diagnostics(snapshot)
    endpoints = endpoint_rows(snapshot)
    if endpoints:
        names = {u["summary"]["settings"]["seed"]: _stream_name(u["summary"]["settings"]) for u in _trajectories(snapshot)}
        compact = [{"Stream": names[r["Stream"]], "Test": r["Environment"].replace("_", " "),
                    "Wins": r["Successes / episodes"], "Final return": r["Mean task return"],
                    "Change*": r["Change from own n=0 (common four)"], "Budget mean*": r["Budget-averaged return (common four)"],
                    "Collisions": r["Collisions"], "New intervals": r["Acquired"], "Hours": r["Active hours"]} for r in endpoints]
        outputs.append(_table(compact, "Unassisted Endpoints",
            "Wins/final return use all eight endpoint layouts. *Return change and mean return over the sample budget use the repeated common four. Trapezoids require all five "
            "checkpoints and use actual acquisition spacing through endpoint overshoot, without extrapolation. Unavailable is not zero."))
    references = [u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "historical_reference"]
    if references:
        outputs.append(_table([{"Reference": s.get("label", s["settings"].get("condition")),
                                "Source": s.get("source"), "Comparability": s.get("comparability"),
                                "Mean task return": s.get("mean_task_return"), "Successes": s.get("successes"),
                                "Episodes": s.get("episode_count")} for s in references], "Historical References",
                              "Descriptive only: initialization, sampling and assessment may differ; not matched controls."))
    context = snapshot.get("references", {})
    if context.get("rows"):
        outputs.append(_table(context["rows"], "Historical Unassisted Endpoints",
            "Descriptive context, not matched controls: prior FD+TD/rank-64 confirmation used different initialization, "
            "streams and evaluation layouts. Success counts are conditional on those fitted agents."))
        outputs.append(_collapsed([_table([{k: v for k, v in row.items() if k != "settings"}
                                          for row in context.get("sources", [])], "Reference Provenance",
            "Source summary hashes pin the retained endpoint records.")], "Historical source receipts"))
    inventory = [{"Unit": u["name"], "Operation": u["summary"]["operation"],
                  "Active seconds": u["summary"].get("active_seconds"),
                  "Summary": _link("summary.json", u, directory, "sealed summary")}
                 for u in snapshot["units"]]
    if inventory:
        # Links are rendered separately; the small table never expands nested JSON.
        links = " ".join(_link("summary.json", u, directory, u["name"]) for u in snapshot["units"])
        outputs.append(_collapsed([_table([{k: v for k, v in r.items() if k != "Summary"} for r in inventory], "Sealed Units"),
                                   _html("<p>" + links + "</p>", "Scalar summary links; Fisher/count and post-update EWC/FD diagnostics remain in artifacts.")],
                                  "Provenance, Fisher / count diagnostics and compute"))
    return outputs


def conclusion(snapshot):
    text = "### Fix 8 Interpretation\n\n"
    if not snapshot["complete"]:
        text += "**Provisional / incomplete.** Unsealed units are excluded from scientific results. "
        active = snapshot["progress"].get("active_progress", {})
        total = active.get("total")
        if _count(total) and total > 0 and _count(active.get("n")) and active["n"] >= total:
            endpoint = [p for p in active.get("evaluation_preview", []) if p.get("n") == total]
            observed = sum(p.get("episodes", 0) for p in endpoint)
            text += (f"The active stream reached {active['n']:,} acquired intervals; "
                     f"{observed}/16 final test episodes are saved. Its unfinished endpoint remains provisional "
                     "and is not pooled with sealed results. ")
    if not _trajectories(snapshot):
        text += "No sealed online-learning trajectories yet. "
    else:
        text += f"{snapshot['completed_trajectories']} of two full G streams sealed. "
    if snapshot["complete"]:
        endpoints, changes, win_changes = endpoint_rows(snapshot), {}, {}
        text += "Each received 1,024 new online intervals plus natural episode completion.\n\n"
        text += ("| Test | Full endpoint wins | Mean task return | Return change* | Repeated-four wins: start to final |\n"
                 "| --- | ---: | ---: | ---: | --- |\n")
        for environment in ENVIRONMENTS:
            panels = [p for u in _trajectories(snapshot) for p in u["summary"]["evaluations"]
                      if p["environment"] == environment and p["n"] == _total(u["summary"])]
            episodes = [e for p in panels for e in p["episodes"]]
            values = [r["Change from own n=0 (common four)"] for r in endpoints
                      if r["Environment"] == environment]
            changes[environment] = values
            wins, win_changes[environment] = [], []
            for unit in _trajectories(snapshot):
                summary = unit["summary"]
                initial = next(p for p in summary["evaluations"] if p["environment"] == environment and p["n"] == 0)
                final = next(p for p in summary["evaluations"] if p["environment"] == environment and p["n"] == _total(summary))
                first, last = _common_episodes(summary, initial), _common_episodes(summary, final)
                if len(first) == len(last) == 4:
                    before, after = sum(e["success"] for e in first), sum(e["success"] for e in last)
                    wins.append(_stream_name(summary["settings"]) + f": {before}/4 to {after}/4")
                    win_changes[environment].append(after - before)
            text += ("| " + environment.replace("_", " ") + " | "
                     + str(sum(e["success"] for e in episodes)) + " / " + str(len(episodes))
                     + " | " + _shown(_mean([_task(e) for e in episodes]))
                     + " | " + _shown(_mean(values)) + " | " + "; ".join(wins) + " |\n")
        text += ("\nFull endpoints use eight layouts per stream; *return changes use the repeated common four, not different-sized panels. "
                 "Individual streams and budget-averaged returns remain in the plots/table above.\n\n")
        observed = changes["moderate_A"]
        if observed and all(_number(v) and v > 0 for v in observed):
            text += "**Both streams ended with higher observed moderate-A mean return on the common four layouts.** "
            if not any(v > 0 for v in win_changes["moderate_A"]):
                text += "Those return increases did not translate into a repeated-layout success gain. "
            text += "These are descriptive outcomes for the fitted agents and layouts, not a demonstrated general coaching advantage. "
        else:
            text += ("**A consistent unassisted moderate-A return improvement was not demonstrated across both streams.** "
                     "Successful guided demonstrations alone do not establish persistent student navigation. ")
        if any(v > 0 for v in win_changes["initial_A"]):
            text += "At least one stream gained initial-A successes on the repeated layouts. "
        for unit in _trajectories(snapshot):
            summary = unit["summary"]
            for environment in ENVIRONMENTS:
                counts = [(p["n"], sum(e["success"] for e in _common_episodes(summary, p)))
                          for p in summary["evaluations"] if p["environment"] == environment]
                first = next(v for n, v in counts if n == 0)
                last = next(v for n, v in counts if n == _total(summary))
                peak = max(v for _, v in counts)
                if peak > max(first, last):
                    text += (f"{_stream_name(summary['settings'])}'s {environment.replace('_', ' ')} success "
                             f"temporarily reached {peak}/4 but ended at {last}/4; that gain did not persist. ")
        selection = next((u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "selection"), {})
        if selection.get("epoch_zero_fallback"):
            text += "The initialization retained epoch zero; this fit did not establish a distillation benefit. "
        elif _number(selection.get("selected_epoch")):
            text += f"Development selected distillation epoch {selection['selected_epoch']} before fresh assessment. "
        text += "\n\n"
    return text + ("Both streams share one initialization. Guided training, imitation fidelity and persistent unassisted navigation "
        "are separate outcomes. Historical U / FD+TD results have different initialization, sampling and assessment provenance; "
        "they are descriptive references, not matched controls. No causal coaching effect, population learning superiority, "
        "equivalence, powered null result, sample savings or S estimate is established by this G-only repair.")


def display_progress(snapshot):
    from IPython.display import display

    for output in progress_outputs(snapshot):
        display(output["data"], raw=True)


def display_results(snapshot, notebook_directory=None):
    from IPython.display import display

    for output in result_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def build_notebook(root, notebook=None, base_notebook=None):
    """Refresh four tagged cells, preserving every other historical cell exactly."""
    import nbformat

    root, output = Path(root), Path(notebook) if notebook is not None else DEFAULT_NOTEBOOK
    snapshot = load_report(root)
    _require(output.suffix == ".ipynb" and _safe(output), "output must be a nonsymlink notebook")
    _require(not any((p / "COMPLETED").exists() for p in output.resolve().parents), "output is inside a completed unit")
    _require(not output.resolve().is_relative_to(root.resolve() / "units"), "output must not be inside units")
    candidates = [output, Path(base_notebook) if base_notebook is not None else root / "history.ipynb",
                  root / "history.ipynb", DEFAULT_NOTEBOOK]
    base = next((p for p in candidates if p.exists()), None)
    book = _json(_read(base, MAX_HISTORY_BYTES), base) if base else dict(nbformat.v4.new_notebook())
    _require(book.get("nbformat") == 4 and isinstance(book.get("cells"), list), "base must be a v4 notebook")
    _require(output.resolve() != (root / "history.ipynb").resolve()
             and (base_notebook is None or output.resolve() != Path(base_notebook).resolve()),
             "history copy must not be overwritten")
    book = copy.deepcopy(book)
    history = [c for c in book["cells"] if not c.get("metadata", {}).get(_TAG)]
    used = {c["id"] for c in history if "id" in c}
    _require(len(used) == sum("id" in c for c in history), "duplicate historical cell ids")

    def own(cell, name):
        identifier, index = "plan19-phase3-fix8-" + name, 0
        while identifier in used:
            index += 1
            identifier = f"plan19-phase3-fix8-{name}-{index}"
        used.add(identifier)
        cell["id"], cell["metadata"][_TAG] = identifier, True
        return cell

    bootstrap = ("from pathlib import Path\nimport sys\n"
        "for parent in (Path.cwd(), *Path.cwd().parents):\n"
        "    if (parent / 'numerical_experiment/picar_timely_coaching/report.py').is_file():\n"
        "        if str(parent) not in sys.path:\n            sys.path.insert(0, str(parent))\n"
        "        break\nelse:\n    raise RuntimeError('Open from within the project checkout.')\n"
        "from numerical_experiment.picar_timely_coaching import report as timely_report\n"
        f"timely_snapshot = timely_report.load_report({str(root.resolve())!r})\n")
    progress = own(nbformat.v4.new_code_cell(bootstrap + "timely_report.display_progress(timely_snapshot)",
                                            outputs=progress_outputs(snapshot)), "progress")
    repair = ("\n\n**Execution repair:** an earlier collection stopped on Qwen's invalid `reverse-forward` action. "
        "That attempt and its captures remain preserved. The current frozen producer retries malformed output once, "
        "then uses Qwen's scored choice over the existing eight actions if needed. These recoveries are logged; "
        "they neither fabricate a stop nor execute privileged coach controls.") if snapshot["schema_recovery"] else ""
    if snapshot.get("closing_reserve"):
        repair += ("\n\n**Runtime allocation:** reporting and tests were prepared during GPU execution, allowing the closing "
                   "reserve to shrink from 30 to 15 minutes if needed to finish the approved second stream. The absolute "
                   "eight-hour ceiling, data horizons, seeds and numerical settings did not change.")
    if snapshot.get("final_case_finish"):
        repair += (" The user subsequently authorized completing the single remaining endpoint test and audit. "
                   "A separately archived finish path moved the guard to 7.9 hours, reserving six minutes for closing checks; "
                   "the previous protocol remains intact. No additional learning or calibration was performed.")
    intro = own(nbformat.v4.new_markdown_cell("### Phase 3 Fix 8: Timely Geometric Coaching And Learning\n\n"
        "Earlier four-second guidance gates and delayed commands withheld or preserved stale corrections; angular alignment "
        "alone allowed straight approaches that missed the target. This G-only repair uses per-action text coaching, "
        "incumbent-preserving initialization and two complete learning streams. The calibrated FD+TD learner and "
        "rank-64-plus-diagonal EWC remain fixed; this is not a new FD-versus-replay comparison. The coach supplies "
        "geometry-derived text; numerical simulator state and top-down images are never direct policy inputs. "
        "The task reward is unchanged: planner costs never replace frozen Qwen visual scores or the predeclared "
        "contact/collision events." + repair), "intro")
    results = own(nbformat.v4.new_code_cell(bootstrap + f"timely_report.display_results(timely_snapshot, {str(output.parent.resolve())!r})",
                                           outputs=result_outputs(snapshot, output.parent.resolve())), "results")
    position = 1 if history and history[0].get("cell_type") == "markdown" else 0
    book["cells"] = history[:position] + [progress] + history[position:] + [intro, results,
                        own(nbformat.v4.new_markdown_cell(conclusion(snapshot)), "conclusion")]
    nbformat.validate(copy.deepcopy(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".timely-report-", suffix=".ipynb", dir=output.parent)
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
