"""Bounded scalar-artifact reporting for Plan19 Phase3 Fix12; never replay journals."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

from numerical_experiment.picar_stm_shape import report as _old


VERSION = "plan19-phase3-fix12-report-v1"
_TAG = "plan19_phase3_fix12"
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "cache/numerical_experiment/picar/phase3/action-delivery-fix12-v4"
DEFAULT_NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
OPERATIONS = {"software", "audit", "coaching", "parity", "readiness", "frozen", "calibration", "baseline",
              "trajectory", "selection", "final_audit"}
LABELS = {"R": "Replay/EWC, no STM", "A1-off": "Actor r1, FD off", "A2-off": "Actor r2, FD off",
          "H1-off": "All-heads r1, FD off", "H2-off": "All-heads r2, FD off",
          "O": "Selected FD-free STM", "F": "Same selected STM, calibrated FD"}
COLORS = {"R": "#555555", "O": "#0072b2", "F": "#009e73", "A1-off": "#cc6677",
          "A2-off": "#aa4499", "H1-off": "#dd9900", "H2-off": "#56b4e9"}
MAX_JSON_BYTES, MAX_LARGE_BYTES = 8 * 1024**2, 64 * 1024**2
MAX_PROGRESS_BYTES, MAX_TOTAL_BYTES, MAX_HISTORY_BYTES = 2 * 1024**2, 512 * 1024**2, 64 * 1024**2
MAX_JSON_NODES, MAX_LARGE_NODES, MAX_ROWS = 500_000, 2_000_000, 100_000
MAX_UNITS, MAX_SCAN_DIRS = 128, 512
_number, _shown, _safe = _old._number, _old._shown, _old._safe
_html, _table, _figure, _task = _old._html, _old._table, _old._figure, _old._task
ENVIRONMENTS, CHECKPOINTS = _old.ENVIRONMENTS, _old.CHECKPOINTS


class ArtifactError(ValueError):
    """Unsafe, incompatible, corrupted or oversized scalar evidence."""


def _require(ok, message):
    if not ok:
        raise ArtifactError("Fix12: " + message)


def _read(path, limit):
    path = Path(path)
    _require(_safe(path) and path.is_file(), f"missing/nonregular artifact: {path}")
    _require(path.stat().st_size <= limit, f"artifact size bound exceeded: {path}")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    _require(len(data) <= limit, f"artifact size bound exceeded: {path}")
    return data


def _json(data, context, max_nodes=None):
    def invalid(value):
        raise ArtifactError(f"Fix12: nonfinite JSON in {context}: {value}")

    try:
        value = json.loads(data, parse_constant=invalid)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ArtifactError(f"Fix12: invalid JSON in {context}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON object required: {context}")
    remaining = MAX_JSON_NODES if max_nodes is None else max_nodes

    def visit(item, depth=0):
        nonlocal remaining
        remaining -= 1
        _require(remaining >= 0 and depth <= 32, "JSON complexity bound exceeded")
        if isinstance(item, dict):
            for child in item.values():
                visit(child, depth + 1)
        elif isinstance(item, list):
            _require(len(item) <= MAX_ROWS, "JSON array bound exceeded")
            for child in item:
                visit(child, depth + 1)
        else:
            _require(item is None or type(item) in (bool, str) or _number(item), "nonfinite JSON value")

    visit(value)
    return value


def _rows(value, name):
    _require(isinstance(value, list) and len(value) <= MAX_ROWS
             and all(isinstance(row, dict) for row in value), name + " must be a bounded object list")
    return value


def _schema(value, required=False):
    version = value.get("schema_version", None if required else 1)
    _require(type(version) is int and version == 1, "schema_version must be 1")
    if required:
        _require(isinstance(value.get("version"), str) and bool(value["version"]), "version label required")


def _count(value):
    return type(value) is int and value >= 0


def _children(path, limit=MAX_SCAN_DIRS):
    _require(_safe(path) and path.is_dir(), "unsafe scan directory: " + str(path))
    children = []
    for child in path.iterdir():
        children.append(child)
        _require(len(children) <= limit, "directory scan bound exceeded")
        _require(_safe(child), "symlinked artifact: " + str(child))
    return sorted(children)


def _sealed_unit(path, read):
    """Verify only scalar seals, not metrics, frames, checkpoints or journal closures."""
    _, marker = read(path / "COMPLETED", 16 * 1024)
    data, manifest = read(path / "manifest.json", MAX_JSON_BYTES)
    _require(marker.get("manifest_sha256") == hashlib.sha256(data).hexdigest()
             and manifest.get("status") == "completed", "completion manifest checksum/status mismatch")
    _, config = read(path / "config.json", MAX_JSON_BYTES)
    if "config_hash" in manifest:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        _require(manifest["config_hash"] == hashlib.sha256(canonical.encode()).hexdigest(), "config checksum mismatch")
    large = path.name.partition("-")[0] in ("audit", "trajectory", "frozen", "calibration")
    data, summary = read(path / "summary.json", MAX_LARGE_BYTES if large else MAX_JSON_BYTES,
                         MAX_LARGE_NODES if large else MAX_JSON_NODES)
    files = manifest.get("final_files", {})
    entry = files.get("summary.json", {}) if isinstance(files, dict) else {}
    _require(isinstance(entry, dict) and entry.get("bytes") == len(data)
             and entry.get("sha256") == hashlib.sha256(data).hexdigest(), "sealed summary checksum mismatch")
    return config, summary, {"path": str(path / "manifest.json"),
                            "sha256": marker["manifest_sha256"], "summary_sha256": entry["sha256"]}


def _panels(summary):
    try:
        return _old._panels(summary)
    except ValueError as exc:
        raise ArtifactError(str(exc)) from exc


def _summary(value, config):
    _schema(value, required=True)
    operation, settings = value.get("operation"), value.get("settings")
    _require(isinstance(operation, str) and operation in OPERATIONS and isinstance(settings, dict),
             "invalid operation/settings")
    _require(config.get("operation") == operation and config.get("settings") == settings,
             "summary/config operation/settings mismatch")
    for field in ("active_seconds", "seconds"):
        _require(field not in value or (_number(value[field]) and value[field] >= 0), "invalid " + field)
    if "episodes" in value:
        _require(isinstance(value["episodes"], list) or (operation in ("coaching", "readiness")
                 and _count(value["episodes"])), "invalid operation-specific episodes")
    for field in ("episode_summaries", "metrics", "archive_metrics", "action_metrics", "coaching_metrics"):
        if field in value:
            _rows(value[field], field)
    if operation == "trajectory":
        _require(settings.get("phase") in ("development", "assessment")
                 and type(settings.get("replica")) is int and settings["replica"] in (0, 1)
                 and _count(settings.get("seed")), "invalid trajectory phase/replica/seed")
        _require(settings.get("condition") in LABELS and settings.get("shape") in _old.STM_PARAMETERS
                 and isinstance(settings.get("recipe"), dict) and _count(value.get("n")),
                 "invalid trajectory condition/shape/recipe/n")
        condition, shape = settings["condition"], settings["shape"]
        _require((condition == "R" and shape == "R") or (condition != "R" and shape != "R"),
                 "condition/shape mismatch")
        _require(not condition.endswith("-off") or shape == condition[:-4], "off condition/shape mismatch")
        coefficient = settings["recipe"].get("fd_strength", settings["recipe"].get("fd_coefficient"))
        _require(coefficient is None or (_number(coefficient) and coefficient >= 0), "invalid FD coefficient")
        _require(condition == "F" or coefficient in (None, 0), "FD-free condition requires zero coefficient")
    for episode in value.get("episodes", []) if isinstance(value.get("episodes", []), list) else []:
        try:
            _old._episode(episode)
        except ValueError as exc:
            raise ArtifactError(str(exc)) from exc
    for panel in _panels(value):
        _require(isinstance(panel.get("environment"), str) and _count(panel.get("n")), "invalid evaluation identity")
        episodes = _rows(panel.get("episodes"), "evaluation episodes")
        if operation in ("trajectory", "baseline"):
            _require(panel["environment"] in ENVIRONMENTS and panel["n"] in CHECKPOINTS
                     and _count(panel.get("acquired_count")) and panel["acquired_count"] >= panel["n"]
                     and (panel["n"] != 0 or panel["acquired_count"] == 0), "invalid evaluation acquisition clock")
            _require(len(episodes) in ((4, 8) if panel["n"] in (0, 1024) else (4,)), "invalid panel denominator")
        ids = [_old._layout_id(e) for e in episodes]
        _require(all(type(i) in (str, int) for i in ids) and len(set(ids)) == len(ids), "duplicate/missing layout identity")
        for episode in episodes:
            try:
                _old._episode(episode, heldout=True)
            except ValueError as exc:
                raise ArtifactError(str(exc)) from exc
    for panel in _rows(value.get("original_evaluations", []), "original evaluations"):
        _require(isinstance(panel.get("environment"), str), "invalid original environment")
        for episode in _rows(panel.get("episodes"), "original episodes"):
            try:
                _old._episode(episode, heldout=True)
            except ValueError as exc:
                raise ArtifactError(str(exc)) from exc
    if operation == "trajectory":
        for environment in ENVIRONMENTS:
            panels = sorted((p for p in _panels(value) if p["environment"] == environment), key=lambda p: p["n"])
            _require(all(a["acquired_count"] <= b["acquired_count"] for a, b in zip(panels, panels[1:])),
                     "actual acquisition clock regressed")
            if panels and panels[0]["n"] == 0:
                common = set(_old._common_ids(panels[0]))
                _require(all(common <= {_old._layout_id(e) for e in p["episodes"]} for p in panels),
                         "common-four layout identities changed")


def load_report(root=DEFAULT_ROOT):
    """Read progress plus sealed config/summary files; unfinished summaries are ignored."""
    root, total = Path(root), 0
    _require(_safe(root) and (not root.exists() or root.is_dir()), "unsafe campaign root")

    def read(path, limit=MAX_JSON_BYTES, nodes=None):
        nonlocal total
        data = _read(path, limit)
        total += len(data)
        _require(total <= MAX_TOTAL_BYTES, "total scalar artifact bound exceeded")
        return data, _json(data, path, nodes)

    progress_path = root / "progress.json"
    progress = read(progress_path, MAX_PROGRESS_BYTES)[1] if progress_path.exists() else {}
    _schema(progress)
    for field in ("charged_seconds", "max_hours"):
        _require(field not in progress or (_number(progress[field]) and progress[field] >= 0), "invalid progress." + field)
    for field in ("completed_units", "completed_trajectories", "planned_trajectories"):
        _require(field not in progress or _count(progress[field]), "invalid progress." + field)
    _require(isinstance(progress.get("active_progress", {}), dict), "active_progress must be an object")
    units, pending = [], []
    directory = root / "units"
    if directory.exists():
        for child in _children(directory, MAX_SCAN_DIRS):
            if not child.is_dir():
                continue
            _require(len(units) + len(pending) < MAX_UNITS, "unit count bound exceeded")
            if not (child / "COMPLETED").exists():
                pending.append(child.name)
                continue
            config, summary, seal = _sealed_unit(child, read)
            _summary(summary, config)
            units.append({"name": child.name, "path": str(child.resolve()), "config": config,
                          "summary": summary, "seal": seal})
    snapshot = {"root": str(root.resolve()), "progress": progress, "units": units, "pending": pending,
                "progress_saved_at": datetime.fromtimestamp(progress_path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
                if progress_path.exists() else None}
    streams = [u for u in units if u["summary"]["operation"] == "trajectory"]
    identities = [(s["settings"]["phase"], s["settings"]["replica"], s["settings"]["condition"],
                   json.dumps(s["settings"]["recipe"], sort_keys=True)) for s in (u["summary"] for u in streams)]
    _require(len(identities) == len(set(identities)), "duplicate trajectory identity/recipe")
    finished = [u for u in streams if _old._finished(u)]
    snapshot["completed_trajectories"] = len(finished)
    snapshot["planned_trajectories"] = progress.get("planned_trajectories")
    selections = [u["summary"] for u in units if u["summary"]["operation"] == "selection"]
    _require(len(selections) <= 1, "multiple selections")
    replicas = selections[0].get("assessment_replicas", 2) if selections else 2
    _require(type(replicas) is int and replicas in (1, 2), "invalid assessment replica allocation")
    development = {u["summary"]["settings"]["condition"] for u in finished
                   if u["summary"]["settings"]["phase"] == "development"}
    fresh = {(u["summary"]["settings"]["replica"], u["summary"]["settings"]["condition"]) for u in finished
             if u["summary"]["settings"]["phase"] == "assessment"}
    snapshot["complete"] = (progress.get("status") == "completed" and not pending and bool(selections)
        and {"R", "A1-off", "A2-off", "H1-off", "H2-off", "F"} <= development
        and fresh == {(replica, condition) for replica in range(replicas) for condition in ("R", "O", "F")}
        and progress.get("completed_units") == len(units)
        and progress.get("completed_trajectories") == len(finished)
        and snapshot["planned_trajectories"] == len(finished)
        and len(finished) == len(streams)
        and any(u["summary"]["operation"] == "final_audit" and u["summary"].get("passed") is True for u in units))
    return snapshot


def _units(snapshot, operation):
    return [u for u in snapshot["units"] if u["summary"]["operation"] == operation]


def progress_outputs(snapshot):
    p = snapshot["progress"]
    active, forecast = p.get("active_progress", {}), p.get("forecast", {})
    remaining = forecast.get("remaining_hours") if isinstance(forecast, dict) else None
    remaining = "--".join(map(_shown, remaining)) if isinstance(remaining, list) else _shown(remaining)
    readiness = p.get("readiness")
    if isinstance(readiness, dict):
        readiness = readiness.get("status", "passed" if readiness.get("passed") is True else
                                  "FAILED" if readiness.get("passed") is False else None)
    note = (f"Stage: {_shown(p.get('stage'))}; status: {_shown(p.get('status'))}. "
        f"Sealed units: {len(snapshot['units'])}; trajectories: {snapshot['completed_trajectories']} / "
        f"{_shown(snapshot['planned_trajectories'])}. Acquisitions: {_shown(active.get('n', active.get('acquired_count')))} (new training). "
        f"Charged hours: {_shown(p['charged_seconds'] / 3600 if 'charged_seconds' in p else None)}; "
        f"remaining forecast: {remaining} h; ceiling (h): {_shown(p.get('max_hours'))}. "
        f"Readiness: {_shown(readiness)}. Latest refresh: {_shown(p.get('updated_at', snapshot['progress_saved_at']))}. "
        "Unsealed progress is operational, not scientific evidence. Missing measurements are pending.")
    if p.get("stage") == "readiness":
        note += f" Timing-panel episodes completed: {_shown(active.get('episodes'))} / 24; no fitting."
    decisions = p.get("decisions", [])
    if isinstance(decisions, list):
        note += " " + " ".join((str(d) if isinstance(d, str) else str(d.get("reason", d.get("stage", ""))))[:300]
                                for d in decisions[-3:] if isinstance(d, (str, dict)))
    return [_html("<h4>Progress</h4><p>" + html.escape(note) + "</p>", note)]


def _artifact_link(path, notebook_directory, label):
    path = Path(path)
    if not _safe(path) or not path.is_file():
        return ""
    href = quote(os.path.relpath(path.resolve(), notebook_directory), safe="/.")
    return '<a href="' + html.escape(href, quote=True) + '">' + html.escape(label) + '</a>'


def recording_outputs(snapshot, notebook_directory):
    """Collapsed taxonomy, deterministic core first, at most three linked episodes/leaf."""
    tree = {"audit": {}, "frozen-checkpoint": {}, "new-learning": {}}
    baselines = {(u["summary"]["settings"].get("phase"), u["summary"]["settings"].get("replica")): u
                 for u in _units(snapshot, "baseline")}
    for unit in snapshot["units"]:
        s, settings = unit["summary"], unit["summary"]["settings"]
        reference_origin = unit
        if s.get("early_failure") and s.get("source_unit"):
            source_path = Path(s["source_unit"])
            _require(_safe(source_path) and source_path.is_dir()
                     and source_path.resolve().parent == Path(snapshot["root"])/"units",
                     "unsafe diagnostic recording origin")
            reference_origin = {**unit, "path": str(source_path.resolve())}
        category = {"audit": "audit", "coaching": "audit", "readiness": "audit",
                    "frozen": "frozen-checkpoint", "trajectory": "new-learning"}.get(s["operation"])
        if category is None:
            continue
        saved_episodes = s.get("episodes", [])
        if not isinstance(saved_episodes, list):
            saved_episodes = s.get("episode_summaries", [])
        for panel, episodes in [(None, saved_episodes)] + [(p, p["episodes"]) for p in _panels(s)]:
            for e in episodes:
                origin = reference_origin
                if s["operation"] == "trajectory" and panel is not None and panel["n"] == 0:
                    origin = baselines.get((settings.get("phase"), settings.get("replica")), unit)
                links = []
                for video in (e.get("videos") or [])[:4]:
                    path = Path(video["path"])
                    path = path if path.is_absolute() else Path(origin["path"]) / path
                    if not path.resolve().is_relative_to(Path(origin["path"])):
                        continue
                    link = _artifact_link(path, notebook_directory, str(video.get("view", "camera + top-down")))
                    if link:
                        links.append(link)
                if not links:
                    continue
                environment = (panel or {}).get("environment", e.get("environment"))
                difficulty = e.get("difficulty", e.get("difficulty_start"))
                difficulty = ("Initial" if environment == "initial_A" or difficulty == 0 else "Final"
                              if environment == "final_A" or difficulty == 1 else "Medium" if _number(difficulty) else "Unknown difficulty")
                n = (panel or {}).get("n", e.get("n"))
                stage = str(n) if panel is not None else ("before/early (0-255)" if _number(n) and n < 256 else
                    "mid (256-767)" if _number(n) and n < 768 else "late/final (768+)" if _number(n) else "unknown")
                viewing = "unassisted evaluation" if panel is not None or e.get("evaluation") else "training"
                if s["operation"] == "readiness":
                    coached = e.get("guidance_status") == "coached" or bool(e.get("coaching_events"))
                    viewing = "timing diagnostic, advice available" if coached else "timing diagnostic, no current advice"
                key = (str(settings.get("condition", e.get("condition", "unspecified"))),
                       f"{settings.get('phase', 'diagnosis')} / seed {settings.get('seed', e.get('seed', 'unknown'))}",
                       viewing,
                       difficulty, "learning checkpoint " + stage,
                       "success" if e.get("success") else "failure")
                node = tree[category]
                for part in key:
                    node = node.setdefault(part, {})
                node.setdefault("_clips", []).append((e, links))
    plain = ["Recordings: descriptive examples, not estimates of success rates."]

    def render(node):
        if "_clips" in node:
            clips = sorted(node["_clips"], key=lambda pair: (
                not (pair[0].get("preselected") or any(v.get("selection") == "preselected" for v in pair[0].get("videos", []))),
                str(pair[0].get("episode_id", pair[0].get("seed", "")))))[:3]
            plain.append(f"{len(clips)} recorded examples")
            return "<ul>" + "".join("<li>" + html.escape(str(e.get("episode_id", e.get("seed", "episode"))))
                                      + " (n=" + html.escape(str(e.get("n", "unknown"))) + "): "
                                      + "; ".join(links) + "</li>" for e, links in clips) + "</ul>"
        if not node:
            plain.append("No recorded examples")
            return "<p>No recorded examples.</p>"
        return "".join("<details><summary>" + html.escape(key) + "</summary>" + render(value) + "</details>"
                       for key, value in sorted(node.items()))

    markup = '<h4>Recordings</h4><p>Saved camera/top-down footage only; up to three episodes per leaf.</p>' + render(tree)
    return [_html(markup, "\n".join(plain))]


def runtime_outputs(snapshot):
    audits = _units(snapshot, "audit")
    if not audits:
        return [_html("<h4>Saved Runtime Audit</h4><p>Pending sealed evidence.</p>", "Saved runtime audit pending sealed evidence.")]
    outputs = []
    for unit in audits:
        s = unit["summary"]
        audit_rows = copy.deepcopy(s.get("by_condition_phase", [])[:24])
        for row in audit_rows:
            if row.get("condition") == "G":
                row["condition"] = "teacher (saved G)" if row.get("phase") == "teacher_collection" else "common initialization (saved G)"
        outputs.append(_table(audit_rows, "Saved Runtime Audit",
            "Saved-recording selection, not a campaign-wide estimate. Pending/expired intervals are not counts of independent inference jobs."))
        latency, times = s.get("latency_rows", []), s.get("time_rows", [])
        if not latency and not times:
            continue
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
        # Scatter bounded aggregates rather than a potentially huge per-frame trace.
        buckets = s.get("elapsed_buckets", [])
        points = buckets or latency[:2000]
        for condition in sorted({str(r.get("condition", "unknown")) for r in points}):
            rows = [r for r in points if str(r.get("condition", "unknown")) == condition
                    and _number(r.get("inference_seconds", r.get("latency_mean_s")))]
            axes[0].plot([r.get("elapsed_s", r.get("elapsed_bucket_s")) for r in rows],
                         [r.get("inference_seconds", r.get("latency_mean_s")) for r in rows], ".", label=condition)
        axes[0].axhline(1., color="#aa3333", linestyle="--", label="1 s deadline")
        axes[0].set(xlabel="Elapsed episode time (simulator s)", ylabel="Completed inference (wall s)")
        axes[0].legend(fontsize=6)
        categories = ("moving", "policy_stop", "coach_stop", "runtime_stop", "startup", "unknown")
        values = [sum(r.get("seconds", 0) for r in times if r.get("state") == key) for key in categories]
        axes[1].barh(categories, values, color=["#009e73", "#0072b2", "#aa4499", "#cc6677", "#999999", "#dd9900"])
        axes[1].set(xlabel="Executed simulator seconds")
        fig.tight_layout()
        outputs.append(_figure(fig, "Saved timing: inference wall clock and executed simulator duration are separate. History length missing from originals remains unknown."))
        plt.close(fig)
    return outputs


def evaluation_rows(snapshot):
    return _old.evaluation_rows(snapshot)


def area_rows(snapshot):
    return _old.area_rows(snapshot)


def endpoint_rows(snapshot):
    return _old.endpoint_rows(snapshot)


def frozen_rows(snapshot):
    """Eight-layout paired changes conditional on fixed weights, not new learning."""
    rows = []
    for unit in _units(snapshot, "frozen"):
        s, settings = unit["summary"], unit["summary"]["settings"]
        for panel in _panels(s):
            originals = [p for p in s.get("original_evaluations", []) if p["environment"] == panel["environment"]]
            _require(len(originals) <= 1, "ambiguous original frozen panel")
            before = originals[0]["episodes"] if originals else []
            after = panel["episodes"]
            paired = _old._paired(before, after)
            row = {"Condition": settings.get("condition"), "Replica": settings.get("replica"),
                   "Environment": panel["environment"], "Pairs": paired["Pairs"] if paired else 0,
                   "Original return": sum(map(_task, before)) / len(before) if before else None,
                   "Repaired return": sum(map(_task, after)) / len(after) if after else None,
                   "Paired change": paired["Paired change"] if paired else None,
                   "Layout SE": paired["SE"] if paired else None,
                   "Original episodes": len(before), "Repaired episodes": len(after)}
            if paired:
                for field in ("fallback_seconds", "accepted_seconds", "moving_seconds", "path_progress_m"):
                    def metric(e):
                        return e.get(field, e.get("delivery_health", {}).get(field))
                    if all(_number(metric(e)) for e in before + after):
                        row["Change " + field] = (sum(metric(e) for e in after) - sum(metric(e) for e in before)) / 8
                for field in ("success", "collision", "timeout"):
                    if all(type(e.get(field)) is bool for e in before + after):
                        row["Change " + field] = (sum(e[field] for e in after) - sum(e[field] for e in before)) / 8
            rows.append(row)
    return rows


def contrast_rows(snapshot):
    """Fresh R/O/F endpoints, paired within seed and layout; no frame pooling."""
    rows = []
    streams = [u for u in _units(snapshot, "trajectory") if u["summary"]["settings"]["phase"] == "assessment"]
    for unit in streams:
        settings = unit["summary"]["settings"]
        for comparator in ("R", "O"):
            if settings["condition"] == comparator or (comparator == "O" and settings["condition"] != "F"):
                continue
            candidates = [u for u in streams if u["summary"]["settings"]["condition"] == comparator
                and all(u["summary"]["settings"][k] == settings[k] for k in ("seed", "replica"))]
            if comparator == "O":
                candidates = [u for u in candidates if u["summary"]["settings"]["shape"] == settings["shape"]
                    and {k: v for k, v in u["summary"]["settings"]["recipe"].items() if k not in ("fd_strength", "fd_coefficient")}
                    == {k: v for k, v in settings["recipe"].items() if k not in ("fd_strength", "fd_coefficient")}]
            _require(len(candidates) <= 1, "ambiguous fresh comparator")
            if not candidates:
                continue
            for environment in ENVIRONMENTS:
                before = _old._environment_panels(candidates[0]["summary"], environment).get(1024, {}).get("episodes", [])
                after = _old._environment_panels(unit["summary"], environment).get(1024, {}).get("episodes", [])
                paired = _old._paired(before, after)
                if paired:
                    rows.append({"Condition": settings["condition"], "Comparator": comparator,
                                 "Replica": settings["replica"], "Environment": environment, **paired})
    return rows


def _frozen_outputs(snapshot):
    rows = frozen_rows(snapshot)
    outputs = [_table(rows, "Existing Weights: No Additional Learning",
        "Same eight layouts per environment. Layout SE conditions on a fixed trained agent; missing execution-health measurements are not zero.")]
    paired = [r for r in rows if r["Pairs"] == 8]
    if paired:
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(8, 2.8))
        labels = [f"{r['Condition']} / {r['Replica']} / {r['Environment']}" for r in paired]
        axis.errorbar(range(len(paired)), [r["Paired change"] for r in paired],
                      yerr=[r["Layout SE"] for r in paired], fmt="o", color="#0072b2")
        axis.axhline(0., color="#999999", linewidth=1)
        axis.set(xticks=range(len(paired)), xticklabels=labels, ylabel="Repaired - original raw return")
        axis.tick_params(axis="x", labelrotation=70, labelsize=6)
        fig.tight_layout()
        outputs.append(_figure(fig, "Frozen checkpoints: paired-layout changes with layout SE, no additional learning."))
        plt.close(fig)
    return outputs


def _readiness_outputs(snapshot):
    units = _units(snapshot, "readiness")
    if not units:
        return [_html("<h4>Sustained Readiness</h4><p>Pending sealed evidence; expensive learning is not admitted.</p>",
                      "Sustained readiness pending sealed evidence.")]
    outputs = []
    for unit in units:
        s = unit["summary"]
        passed = s.get("passed") is True
        title = "Sustained Readiness: PASSED" if passed else "Sustained Readiness: FAILED"
        row = {"Episodes (target >=24)": s.get("episodes"),
               "p95 service s (<=0.8)": s.get("service_p95_seconds"),
               "p99 service s (<1)": s.get("service_p99_seconds"),
               "Fallback fraction (<=0.01)": s.get("fallback_fraction"),
               "Longest streak (<3)": s.get("maximum_fallback_streak"),
               "Nonstartup intervals": s.get("nonstartup_intervals"), "Service samples": s.get("service_samples")}
        outputs.append(_table([row], title, "Engineering panel, not a population guarantee." if passed else
                              "Next expensive scope is paused pending engineering review. A failed target is not a pending measurement."))
        episodes = s.get("episode_summaries", [])
        if any(_number(r.get("full_service_seconds")) for e in episodes for r in e.get("runtime_rows", [])):
            import matplotlib.pyplot as plt
            colors = {"initial_A": "#0072b2", "mid_A": "#cc6677", "final_A": "#009e73"}
            names = {"initial_A": "Initial A", "mid_A": "Medium A", "final_A": "Final A"}
            fig, axes = plt.subplots(1, 2, figsize=(9, 2.7))
            used = set()
            for index, episode in enumerate(episodes):
                environment = episode.get("environment")
                color = colors.get(environment, "#555555")
                timed = [r for r in episode.get("runtime_rows", [])
                         if _number(r.get("full_service_seconds")) and _number(r.get("end_time"))]
                if timed:
                    axes[0].plot([r["end_time"] for r in timed], [r["full_service_seconds"] for r in timed],
                        color=color, alpha=.7, linewidth=1,
                        label=names.get(environment, environment) if environment not in used else None)
                    used.add(environment)
                fraction = episode.get("delivery_health", {}).get("fallback_fraction")
                if _number(fraction):
                    axes[1].bar(index+1, 100*fraction, color=color, width=.65)
            axes[0].axhline(1., color="#444444", linestyle="--", linewidth=1, label="1 s deadline")
            axes[0].axhline(.8, color="#777777", linestyle=":", linewidth=1, label="0.8 s target")
            axes[0].set(xlabel="Episode time (s)", ylabel="Full decision service (s)")
            axes[0].legend(fontsize=7, ncol=2, loc="upper left")
            axes[1].set(xlabel="Saved diagnostic episode", ylabel="Runtime-forced stops (%)", ylim=(0, 100),
                        xticks=range(1, len(episodes)+1))
            fig.tight_layout()
            outputs.append(_figure(fig, "Completed inference jobs and fallback intervals in the saved timing panel; "
                "colors identify task difficulty. Episode lines are diagnostics, not confidence intervals."))
    return outputs


def _learning_outputs(snapshot):
    rows, areas = evaluation_rows(snapshot), area_rows(snapshot)
    if not rows:
        return [_html("<h4>New Learning</h4><p>Pending sealed trajectories.</p>", "New learning pending sealed trajectories.")]
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    for axis, environment in zip(axes, ENVIRONMENTS):
        for name in sorted({r["Unit"] for r in rows}):
            points = sorted((r for r in rows if r["Unit"] == name and r["Environment"] == environment), key=lambda r: r["n"])
            if not points:
                continue
            first = points[0]
            axis.plot([p["acquired_count"] for p in points], [p["task_return"] for p in points], ".-",
                color=COLORS[first["Condition"]], label=f"{first['Condition']}: {first['Phase']} {first['Replica']}")
        axis.set(title=environment, xlabel="New physical acquisitions", ylabel="Raw task return (common four)")
        axis.legend(fontsize=6)
    fig.tight_layout()
    outputs = [_figure(fig, "New learning, separately from fixed-weight diagnosis. Initial/Final A are environments, not learning stages.")]
    plt.close(fig)
    columns = ("Phase", "Condition", "Replica", "Environment", "Budget-averaged return", "Baseline-relative gain", "Area difference vs R", "Online seconds")
    outputs.append(_table([{k: r[k] for k in columns} for r in areas], "Equal New-Data Budget",
        "Average performance while spending the same new-data budget; actual episode-boundary counts, no extrapolation and no samples-saved percentage."))
    retention = _old.retention_rows(snapshot)
    outputs.append(_table([{k: v for k, v in row.items() if k != "Unit"} for row in retention], "Retention And Final-A Learning",
        "The +/-1 raw-return-unit band is two-sided and can exclude better retention. Development matching does not guarantee fresh matching."))
    outputs.append(_table(contrast_rows(snapshot), "Fresh Seed Contrasts",
        "Layout-paired endpoint differences and t intervals, separately per online seed; not agent-level significance."))
    return outputs


def result_outputs(snapshot, notebook_directory=None):
    directory = Path(notebook_directory or snapshot["root"])
    outputs = runtime_outputs(snapshot)
    outputs.extend(_readiness_outputs(snapshot))
    outputs.extend(_frozen_outputs(snapshot))
    for operation, title in (("parity", "Numerical Parity"), ("selection", "Development Selection")):
        units = _units(snapshot, operation)
        rows = [{"Unit": u["name"], **{k: v for k, v in u["summary"].items()
                if k in ("passed", "status", "selected_shape", "assessment_replicas")
                and not isinstance(v, (dict, list))}} for u in units]
        outputs.append(_table(rows, title, "Pending sealed evidence." if not rows else "Detailed measurements in linked scalar summaries."))
        if operation == "parity":
            maxima = []
            for unit in units:
                samples = unit["summary"].get("rows", [])
                row = {"Fixed histories": len(samples), "Passed": unit["summary"].get("passed")}
                for field in ("feature_max", "feature_relative_l2", "actor_max", "critic_max", "joint_predictive_kl_max",
                              "initial_fisher_factor_relative", "initial_fisher_diagonal_relative",
                              "steering_max_rad", "drive_max_mps"):
                    values = [sample[field] for sample in samples if _number(sample.get(field))]
                    row[field] = max(values) if values else None
                maxima.append(row)
            if maxima:
                outputs.append(_table(maxima, "Maximum Fixed-Input Discrepancies", "Maxima across saved histories/checkpoints, not mean errors; dtype-aware limits are in the sealed summary."))
        if operation == "selection":
            for unit in units:
                selection = unit["summary"].get("off_selection", {})
                candidates = selection.get("candidates", []) if isinstance(selection, dict) else []
                columns = ("condition", "shape", "retention_gap", "matched", "budget_return", "stm_parameters", "active_seconds")
                outputs.append(_table([{k: row[k] for k in columns if k in row} for row in candidates[:8]],
                    "FD-Free Base Selection", "All development candidates, including those excluded by the two-sided retention band."))
    outputs.extend(_learning_outputs(snapshot))
    health = []
    for unit in _units(snapshot, "trajectory"):
        metrics = unit["summary"].get("metrics", [])
        if metrics:
            latest = metrics[-1]
            health.append({"Unit": unit["name"], **{k: v for k, v in latest.items()
                if any(word in k for word in ("nll", "loss", "finite", "fd_", "ewc_", "spectrum"))
                and (v is None or type(v) is bool or _number(v))}})
    panel = _table(health[:16], "Numerical Health", "Latest saved scalars only; full diagnostics remain in artifacts.")
    markup = "<details><summary>Numerical health</summary>" + panel["data"]["text/html"] + "</details>"
    outputs.append(_html(markup, panel["data"]["text/plain"]))
    links = [_artifact_link(Path(snapshot["root"]) / "progress.json", directory, "Live progress (unsealed)")]
    for unit in snapshot["units"]:
        links.extend(_artifact_link(Path(unit["path"]) / name, directory, unit["name"] + "/" + name)
                     for name in ("summary.json", "config.json", "manifest.json"))
        if unit["summary"]["operation"] == "audit":
            links.append(_artifact_link(Path(unit["path"]) / "audit-receipt.json", directory, "Saved-artifact receipt / included IDs"))
            links.extend(_artifact_link(Path(manifest["path"]), directory, "Original manifest: " + Path(manifest["path"]).parent.name)
                         for manifest in unit["summary"].get("manifests", [])[:MAX_UNITS])
    outputs.append(_html("<details><summary>Source artifacts</summary><p>" + "<br>".join(filter(None, links)) + "</p></details>",
                         "Source artifact links: sealed summary/config/manifest; live progress is not sealed evidence."))
    return outputs


def conclusion(snapshot):
    ready = _units(snapshot, "readiness")
    readiness = ready[-1]["summary"] if ready else {}
    readiness_note = ("FAILED; next expensive scope paused" if readiness.get("passed") is False else
                      "passed on the engineering panel" if readiness.get("passed") is True else "pending")
    if readiness.get("early_failure"):
        fraction = readiness.get("fallback_fraction")
        percentage = f"{100*fraction:.1f}%" if _number(fraction) else "unavailable"
        comparisons = _units(snapshot, "parity")
        samples = comparisons[-1]["summary"].get("rows", []) if comparisons else []
        exact = bool(samples) and all(row.get(key) == 0
            for row in samples
            for key in ("feature_max", "actor_max", "critic_max", "steering_max_rad", "drive_max_mps",
                        "initial_fisher_factor_relative", "initial_fisher_diagonal_relative"))
        numerical_note = ("The frozen-input check matched the original features, predictions, controls and local Fisher "
                          "diagnostics exactly. " if exact else "Numerical compatibility is reported in its sealed summary. ")
        return ("#### Fix12 Conclusion\n\n"
            "**Readiness FAILED; no comparative learning was launched.** "
            f"The attempt stopped after {readiness['episodes']} of 24 planned episodes: "
            f"{readiness['nonstartup_fallback_intervals']} / {readiness['nonstartup_intervals']} "
            f"non-startup intervals used runtime fallback ({percentage}); full-service p95/p99 were "
            f"{_shown(readiness.get('service_p95_seconds'))} / {_shown(readiness.get('service_p99_seconds'))} s, "
            f"with a longest timing-fallback streak of {readiness['maximum_fallback_streak']}.\n\n"
            + numerical_note + "The remaining failure is sustained runtime service, not evidence against STM or FD learning. "
            "Existing-weight reevaluation, development selection and fresh R/O/F learning were not started. "
            "The incomplete timing attempt is preserved; its early-failure diagnostic is separately sealed.")
    parity = _units(snapshot, "parity")
    if parity and parity[-1]["summary"].get("passed") is False:
        readiness_note = "not attempted: numerical compatibility failed; no learning launched"
    selection = _units(snapshot, "selection")
    shape = selection[-1]["summary"].get("selected_shape") if selection else None
    frozen = [r for r in frozen_rows(snapshot) if r["Pairs"] == 8]
    frozen_note = (f"{sum(r['Paired change'] for r in frozen) / len(frozen):.3g} raw return "
                   f"across {len(frozen)} fixed-agent/environment panels (8 layout pairs each)" if frozen else "pending")
    contrasts, notes = contrast_rows(snapshot), []
    for condition, comparator in (("O", "R"), ("F", "R"), ("F", "O")):
        for environment in ENVIRONMENTS:
            rows = [r for r in contrasts if (r["Condition"], r["Comparator"], r["Environment"])
                    == (condition, comparator, environment)]
            if rows:
                notes.append(f"{condition}-{comparator} {environment}: {sum(r['Paired change'] for r in rows) / len(rows):.3g} "
                             f"raw return ({len(rows)} online seeds; 8 layout pairs/seed)")
    status = ("Stopped at runtime readiness; no comparative learning launched. " if readiness.get("early_failure")
              else "Completed. " if snapshot["complete"] else "Provisional / incomplete. ")
    return ("#### Fix12 Conclusion\n\n" + status
        + f"Root: `{snapshot['root']}`. Readiness: **{readiness_note}**. "
        + f"Fixed-weight repaired-minus-original change, no additional learning: {frozen_note}. "
        + f"Selected STM shape: {shape or 'pending'}. Fresh endpoint mean contrasts: "
        + ("; ".join(notes) if notes else "pending") + ". "
        + "Runtime-forced stops are not learned stops. Remaining coach/navigation failures require their own evidence. "
        "Layout uncertainty conditions on fixed agents; two online seeds do not establish population significance. "
        "No samples-saved claim is inferred.")


def display_progress(snapshot):
    from IPython.display import display
    for output in progress_outputs(snapshot):
        display(output["data"], raw=True)


def display_recordings(snapshot, notebook_directory=None):
    from IPython.display import display
    for output in recording_outputs(snapshot, notebook_directory or snapshot["root"]):
        display(output["data"], raw=True)


def display_results(snapshot, notebook_directory=None):
    from IPython.display import display
    for output in result_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def build_notebook(root, notebook=DEFAULT_NOTEBOOK, base_notebook=None):
    """Replace only tagged Fix12 cells at their existing positions; preserve all history."""
    import nbformat

    root, output = Path(root), Path(notebook)
    snapshot = load_report(root)
    _require(output.suffix == ".ipynb" and _safe(output), "unsafe notebook output")
    _require(not output.resolve().is_relative_to(root.resolve() / "units")
             and not any((p / "COMPLETED").exists() for p in output.resolve().parents), "output is inside immutable artifacts")
    history = Path(base_notebook) if base_notebook is not None else root / "history.ipynb"
    _require(output.resolve() not in (history.resolve(), (root / "history.ipynb").resolve()), "cannot overwrite history snapshot")
    base = next((p for p in (output, history) if p.exists()), None)
    book = _json(_read(base, MAX_HISTORY_BYTES), base, MAX_LARGE_NODES) if base else dict(nbformat.v4.new_notebook())
    _require(book.get("nbformat") == 4 and isinstance(book.get("cells"), list), "base must be a v4 notebook")
    _require(all(isinstance(c, dict) and isinstance(c.get("metadata", {}), dict) for c in book["cells"]), "invalid notebook cells")
    used = [c["id"] for c in book["cells"] if not c.get("metadata", {}).get(_TAG) and "id" in c]
    _require(len(used) == len(set(used)), "duplicate historical cell ids")
    used = set(used)

    def own(cell, name):
        identifier = "plan19-phase3-fix12-" + name
        while identifier in used:
            identifier += "-new"
        used.add(identifier)
        cell["id"], cell["metadata"][_TAG] = identifier, True
        return cell

    def expression(path):
        path = path.resolve()
        return f"parent / {str(path.relative_to(PROJECT))!r}" if path.is_relative_to(PROJECT) else f"Path({str(path)!r})"

    bootstrap = ("from pathlib import Path\nimport sys\nfor parent in (Path.cwd(), *Path.cwd().parents):\n"
        "    if (parent / 'numerical_experiment/picar_action_delivery/report.py').is_file():\n"
        "        if str(parent) not in sys.path:\n            sys.path.insert(0, str(parent))\n        break\n"
        "else:\n    raise RuntimeError('Open from within the project checkout.')\n"
        "from numerical_experiment.picar_action_delivery import report as delivery_report\n"
        f"delivery_snapshot = delivery_report.load_report({expression(root)})\n")
    version = snapshot["progress"].get("version", "")
    strategy = ("V3 tested causal KV reuse. It was rejected for exceeding the fixed numerical-compatibility "
        "limits before live episodes or learning. " if version.endswith("-v3") else
        "V4 shares frozen vision work, replays the unchanged fixed-grid vision operations and recomputes "
        "every full language prefix. It preserves processed tokens, precision and four-frame LSTM reconstruction, "
        "with no causal KV reuse. " if version.endswith("-v4") else
        "This preliminary version shares frozen vision work while recomputing independent language prefixes. ")
    intro = ("### Phase 3 Fix 12: Reliable Action Delivery And Renewed Learning Comparison\n\n"
        "Earlier Fix11 recordings labeled runtime fallback as 'Startup / fallback action' under delivered guidance. "
        "That overlay was not model advice: pending or late inference could force neutral drive. Earlier outcomes remain "
        "observations of that execution regime, not clean evidence of learned waiting or FD efficacy. "
        "Fix12 separates saved evidence, faithful runtime repair and fixed-weight diagnosis from renewed learning. "
        + strategy + "Exact-output checks and sustained timing, not isolated warm inference, "
        "decide readiness. V1's failed timing pilot and V3's rejected causal-cache comparison are preserved separately; "
        "their costs are included once and neither supplied online training data.\n\n"
        "```text\nSaved action/reward audit -> faithful runtime repair -> sustained timing check\n"
        "                                                        |\n"
        "                          existing weights, new evaluation (no learning)\n"
        "                                                        |\n"
        "                    renewed development selection -> fresh paired learning\n```\n\n"
        "**Design:** reuse the verified Fix10 4x initialization, frozen S128 representation, 4193 dense LTM head "
        "coordinates and rank-64-plus-diagonal EWC; retain the task, reward, one-second action cadence, four-frame "
        "history, replay and 1024-acquisition curriculum. Development compares R (no STM), A1-off/A2-off "
        "(actor ranks 1/2), H1-off/H2-off (actor plus critics ranks 1/2), all FD-free. Select O within the "
        "two-sided +/-1 Initial-A retention band, then calibrate F on O's same architecture using training-only "
        "FD influence. Fresh paired seeds compare R/O/F. This independently selected FD-free base changes "
        "the selection question from Fix11. Runtime readiness and scientific selection remain pending until sealed.\n\n"
        "Initial/Medium/Final describe task difficulty; learning checkpoints describe experience. "
        "The gallery below links saved footage only, without generating examples.")
    cells = [own(nbformat.v4.new_markdown_cell(intro), "intro"),
        own(nbformat.v4.new_code_cell(bootstrap + "delivery_report.display_progress(delivery_snapshot)",
            outputs=progress_outputs(snapshot)), "progress"),
        own(nbformat.v4.new_code_cell(bootstrap + f"delivery_report.display_recordings(delivery_snapshot, {expression(output.parent)})",
            outputs=recording_outputs(snapshot, output.parent.resolve())), "recordings"),
        own(nbformat.v4.new_code_cell(bootstrap + f"delivery_report.display_results(delivery_snapshot, {expression(output.parent)})",
            outputs=result_outputs(snapshot, output.parent.resolve())), "results"),
        own(nbformat.v4.new_markdown_cell(conclusion(snapshot)), "conclusion")]
    result, index, last = [], 0, None
    for cell in book["cells"]:
        if cell.get("metadata", {}).get(_TAG):
            if index < len(cells):
                result.append(cells[index])
                index += 1
            last = len(result)
        else:
            result.append(cell)
    if index < len(cells):
        at = len(result) if last is None else last
        result[at:at] = cells[index:]
    book["cells"] = result
    nbformat.validate(copy.deepcopy(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".action-delivery-report-", suffix=".ipynb", dir=output.parent)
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
