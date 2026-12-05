"""Artifact-only Fix 9 report; no models, checkpoints, frames or event logs are read.

Producer API: root progress.json has stage/status/charged_seconds,
completed_trajectories/active_progress/forecast/max_hours. Sealed units have
version/operation/settings/unit_path in summary.json. Trajectory evaluations use
n/acquired_count/environment and episodes with seed, task_return (or raw_return),
success and optional videos. The first four baseline seeds define learning curves;
all eight baseline seeds define paired endpoint effects. Geometry layout.rows are
aggregate audit distributions; rows contain physics cases with saved layout/trace.
Distillation and resource fields are consumed verbatim below.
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

from numerical_experiment.picar_timely_coaching import report as _prior
from . import VERSION

_TAG = "plan19_phase3_fix9"
DEFAULT_NOTEBOOK = Path(__file__).resolve().parents[1] / "picar/plan19_results.ipynb"
ENVIRONMENTS = ("initial_A", "final_A")
OPERATIONS = {"software", "geometry", "resource", "teacher_diagnostic", "collection",
              "semantic_features", "distillation", "development", "selection", "features",
              "initial_fit", "initial_archive", "trajectory", "audit"}
MAX_JSON_BYTES, MAX_PROGRESS_BYTES, MAX_TOTAL_BYTES = 8 * 1024**2, 1024**2, 64 * 1024**2
MAX_UNITS, MAX_SCAN_DIRS = 128, 512
_number, _shown, _html = _prior._number, _prior._shown, _prior._html
_figure, _mean, _task = _prior._figure, _prior._mean, _prior._task
_trajectories, _layout_id = _prior._trajectories, _prior._layout_id


class ArtifactError(ValueError):
    """Incompatible, unsafe or oversized scalar reporting artifact."""


def _require(ok, message):
    if not ok:
        raise ArtifactError("Fix 9: " + message)


def _table(rows, title, note=""):
    columns = {k for r in rows for k, v in r.items() if v is not None}
    return _prior._table([{k: v for k, v in r.items() if k in columns} for r in rows], title, note)


def _rows(value, context):
    try:
        return _prior._rows(value, context)
    except _prior.ArtifactError as exc:
        raise ArtifactError("Fix 9: " + str(exc)) from exc


def _version(value, required=False):
    _require(value.get("version", None if required else VERSION) == VERSION, "version mismatch")
    _require(type(value.get("schema_version", 1)) is int and value.get("schema_version", 1) == 1,
             "schema_version must be 1")


def load_report(root):
    """Read bounded progress and COMPLETED summaries only; missing roots stay absent."""
    root, total = Path(root), 0
    _require(_prior._safe(root) and (not root.exists() or root.is_dir()), "invalid campaign root")

    def read(path, limit=MAX_JSON_BYTES):
        nonlocal total
        try:
            data = _prior._read(path, limit)
            total += len(data)
            _require(total <= MAX_TOTAL_BYTES, "total scalar artifact bound exceeded")
            return _prior._json(data, path)
        except _prior.ArtifactError as exc:
            raise ArtifactError("Fix 9: " + str(exc)) from exc

    progress = read(root / "progress.json", MAX_PROGRESS_BYTES) if (root / "progress.json").exists() else {}
    _version(progress)
    for key in ("charged_seconds", "max_hours", "completed_trajectories"):
        _require(key not in progress or (_number(progress[key]) and progress[key] >= 0), "invalid progress." + key)
    _require(isinstance(progress.get("active_progress", {}), dict), "active_progress must be an object")
    units, pending, previews = [], [], []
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
                    _version(preview)
                    previews.append({"name": child.name, "progress": preview})
                continue
            _require(_prior._safe(marker) and marker.is_file(), "invalid completion marker")
            value = read(child / "summary.json")
            _version(value, required=True)
            _require(value.get("operation") in OPERATIONS and isinstance(value.get("settings"), dict)
                     and isinstance(value.get("unit_path"), str), "invalid unit operation/settings/unit_path")
            operation, settings = value["operation"], value["settings"]
            for field in ("rows", "episodes", "metrics", "coaching_metrics", "action_metrics", "archive_metrics"):
                if field in value:
                    if field == "episodes" and operation == "selection":
                        _require(_prior._count(value[field]) and value[field] > 0,
                                 "selection.episodes must be a positive count")
                    else:
                        _rows(value[field], field)
            for episode in ([] if operation == "selection" else value.get("episodes", [])):
                _require(type(episode.get("success")) is bool, "episode.success must be Boolean")
                _require(all(isinstance(v.get("path"), str) for v in _rows(episode.get("videos") or [], "videos")), "video path required")
            if operation == "distillation":
                _require(settings.get("hidden_size", value.get("hidden_size")) in (64, 128), "invalid hidden size")
                curves = _rows(value.get("curves", []), "distillation curves")
                _require(bool(curves) and all(_prior._count(r.get("epoch")) and _number(r.get("train_kl"))
                         and _number(r.get("validation_kl")) for r in curves), "invalid distillation curves")
            if operation == "trajectory":
                _require(type(settings.get("index")) is int and settings["index"] in (0, 1)
                         and _prior._count(value.get("n")), "trajectory requires index 0/1 and acquired n")
                _require(_prior._count(settings.get("total", 1024)) and settings.get("total", 1024) > 0, "invalid trajectory total")
            keys = set()
            for panel in _rows(value.get("evaluations", []), "evaluations"):
                key = panel.get("environment"), panel.get("n", 0)
                _require(key[0] in ENVIRONMENTS and _prior._count(key[1]) and key not in keys, "invalid/duplicate panel")
                keys.add(key)
                _require(_prior._count(panel.get("acquired_count", key[1])), "invalid actual acquisition count")
                episodes = _rows(panel.get("episodes"), "panel episodes")
                _require(0 < len(episodes) <= 8, "invalid evaluation denominator")
                ids = [_layout_id(e) for e in episodes]
                _require(all(type(i) in (str, int) for i in ids) and len(set(ids)) == len(ids), "duplicate/missing layout identity")
                for episode in episodes:
                    _require(_number(_task(episode)) and type(episode.get("success")) is bool
                             and not episode.get("guidance_active", False)
                             and not episode.get("exploration_active", False) and not episode.get("learning_active", False)
                             and episode.get("guidance_return", 0) in (None, 0), "invalid/unassisted evaluation episode")
            units.append({"name": child.name, "path": str(child.resolve()), "summary": value})
    alignment = []
    supplements = root / "reporting/alignment"
    if supplements.exists():
        _require(_prior._safe(supplements) and supplements.is_dir(), "invalid alignment directory")
        complete = []
        for index, child in enumerate(supplements.iterdir()):
            _require(index < 8, "alignment scan bound exceeded")
            _require(_prior._safe(child) and child.is_dir(), "invalid alignment supplement")
            if (child / "COMPLETED").exists():
                _require(_prior._safe(child / "COMPLETED") and (child / "COMPLETED").is_file(),
                         "invalid alignment completion marker")
                complete.append(child)
        _require(len(complete) <= 1, "ambiguous alignment supplements")
        for child in complete:
            value = read(child / "summary.json")
            _version(value, required=True)
            _require(value.get("operation") == "alignment_audit", "invalid alignment operation")
            alignment = _rows(value.get("rows", []), "alignment groups")
            _require(len(alignment) <= 24 and all(r.get("hidden_size") in (64, 128)
                and _prior._count(r.get("epoch")) and r.get("split") in ("train", "validation")
                and r.get("group") in ("left", "right", "straight")
                and _number(r.get("steering_error_mean")) for r in alignment), "invalid alignment rows")
    snapshot = {"root": str(root.resolve()), "progress": progress, "units": units,
                "alignment_rows": alignment,
                "pending": pending, "previews": previews, "complete": False}
    streams = _trajectories(snapshot)
    _require(len({u["summary"]["settings"]["index"] for u in streams}) == len(streams), "duplicate stream index")
    for environment in ENVIRONMENTS:
        baselines = [p["episodes"] for u in streams for p in u["summary"].get("evaluations", [])
                     if p["environment"] == environment and p.get("n", 0) == 0]
        if len(baselines) == 2:
            _require([_layout_id(e) for e in baselines[0]] == [_layout_id(e) for e in baselines[1]], "streams require the same baseline layout order")
    finished = sum(u["summary"]["n"] >= u["summary"]["settings"].get("total", 1024) for u in streams)
    snapshot["completed_trajectories"] = finished
    snapshot["complete"] = (progress.get("status") == "completed" and not pending and finished == 2
                            and len(evaluation_rows(snapshot)) == 20 and len(endpoint_rows(snapshot)) == 4
                            and any(u["summary"]["operation"] == "audit" for u in units))
    return snapshot


def evaluation_rows(snapshot):
    """Never switch the longitudinal denominator to eight at the endpoint."""
    rows = []
    for unit in _trajectories(snapshot):
        summary = unit["summary"]
        for panel in summary.get("evaluations", []):
            episodes = _prior._common_episodes(summary, panel)
            if episodes:
                rows.append({"Unit": unit["name"], "Stream": _prior._stream_name(summary["settings"]),
                    "Environment": panel["environment"], "n": panel.get("n", 0), "episodes": 4,
                    "acquired_count": panel.get("acquired_count", panel.get("n", 0)),
                    "task_return": _mean([_task(e) for e in episodes]),
                    "success": sum(e["success"] for e in episodes) / 4})
    return rows


def endpoint_rows(snapshot):
    """Eight matched layout differences, not pooled frames or independent streams."""
    rows = []
    for unit in _trajectories(snapshot):
        summary = unit["summary"]
        for environment in ENVIRONMENTS:
            panels = {p.get("n", 0): p["episodes"] for p in summary.get("evaluations", []) if p["environment"] == environment}
            pre, post = panels.get(0, []), panels.get(summary["settings"].get("total", 1024), [])
            before, after = {_layout_id(e): e for e in pre}, {_layout_id(e): e for e in post}
            if len(before) != 8 or before.keys() != after.keys():
                continue
            differences = [_task(after[k]) - _task(before[k]) for k in before]
            delta = _mean(differences)
            se = math.sqrt(sum((d - delta)**2 for d in differences) / (8 * 7))
            rows.append({"Stream": _prior._stream_name(summary["settings"]), "Environment": environment,
                "Pairs": 8, "Pre return": _mean([_task(e) for e in pre]), "Post return": _mean([_task(e) for e in post]),
                "Paired change": delta, "SE": se, "95% CI lower": delta - 2.364624251 * se,
                "95% CI upper": delta + 2.364624251 * se,
                "Pre wins / 8": sum(e["success"] for e in pre), "Post wins / 8": sum(e["success"] for e in post)})
    return rows


def progress_outputs(snapshot):
    p = snapshot["progress"]
    active = p.get("active_progress") or next((v["progress"] for v in snapshot["previews"]), {})
    forecast = p.get("forecast", {})
    forecast = forecast.get("remaining_hours", forecast.get("reason")) if isinstance(forecast, dict) else forecast
    forecast = "--".join(_shown(x) for x in forecast) + " h" if isinstance(forecast, list) else _shown(forecast)
    outputs = [_table([{"Status": p.get("status", "Not started"), "Stage": p.get("stage", "Pending"),
        "Sealed units": len(snapshot["units"]), "Incomplete units": len(snapshot["pending"]),
        "Trajectories": f"{snapshot['completed_trajectories']} / 2", "Acquisitions": (
            str(active["n"]) if p.get("stage") == "collection" and "n" in active else
            f"{active['n']} / {_shown(active.get('total'))}" if "n" in active else None),
        "Epoch": active.get("epoch"), "Charged hours": p.get("charged_seconds", 0) / 3600,
        "Ceiling (h)": p.get("max_hours", 14), "Remaining forecast": forecast}], "Fix 9 Progress",
        ("Completed." if snapshot["complete"] else "Provisional / incomplete. Progress is operational, not sealed scientific evidence.")
        + (" Collection acquisitions count physical intervals; completion requires 1,024 usable teacher histories, which can require more captures."
           if p.get("stage") == "collection" else ""))]
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] == "resource":
            fields = ("resolution", "feature_median_s", "feature_p95_s", "teacher_seconds", "merged_tokens",
                      "peak_vram_gb", "device_used_gb", "peak_reserved_gb")
            if s.get("rows"):
                outputs.append(_table([{**{k: r.get(k) for k in fields},
                    **{k: r.get("grid", {}).get(k) for k in ("processed_width", "processed_height")}}
                    for r in s["rows"]], "Early Resource Profile",
                    f"Model loading: {_shown(s.get('model_load_seconds'))} s; selected resolution: "
                    + " x ".join(map(str, s.get("selected_resolution", []))) + ". " + str(s.get("selection_reason", ""))
                    + " Processor dimensions and merged tokens describe effective resolution, not nominal camera size. "
                    "Single-image timing is not live camera-to-execution latency; that diagnostic is reported separately when measured."))
            outputs.append(_table(s.get("head_profiles", []), "Measured Head Updates / Fisher",
                "Seconds per measured operation on synthetic head inputs, not acquired training data. "
                + ("This supplement uses a populated rank-64 archive."
                   if s["settings"].get("supplement") else "Initial timing uses one fresh factor; the populated-archive supplement measures full-rank cost.")))
        if s["operation"] in ("teacher_diagnostic", "collection"):
            timing = {k: s.get("live_timings", {})[k] for k in ("camera_to_command_median_s", "camera_to_command_p95_s",
                "physical_intervals", "policy_commands", "fallback_actions", "fallback_fraction") if k in s.get("live_timings", {})}
            if timing:
                outputs.append(_table([{"Stage": s["operation"], **timing}], "Live Camera-To-Execution Diagnostic",
                    "Actual physical-time receipts include queued inference; these are not single-image feature timings."))
    return outputs


def _geometry_outputs(snapshot):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 2), layout="constrained")
    axis = figure.subplots()
    n = list(range(0, 1025, 8))
    smooth = lambda x: (lambda z: 6*z**5 - 15*z**4 + 10*z**3)(min(1., max(0., x)))
    axis.plot(n, [smooth((x/1024-.125)/.75) for x in n], label="Barrier difficulty: broad to blocking")
    axis.plot(n, [.5*(1-smooth((x/1024-.125)/.625)) for x in n], label="Guidance probability")
    axis.axvline(768, color="gray", linestyle=":")
    axis.set(xlabel="Unique online acquisitions; target-bearing law stays fixed", ylabel="Declared schedule")
    axis.legend(fontsize=8)
    outputs = [_figure(figure, "Stationary initialization uses broad target bearings and barrier positions at guidance probability .50. "
        "Reset difficulty changes smoothly; guidance reaches zero at 768. Final A requires obstruction, unlike Fix 8's endpoint. This diagram is not measured geometry.")]
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] != "geometry":
            continue
        rows = s.get("layout", {}).get("rows", [])
        if rows:
            figure = Figure(figsize=(8, 2.6), layout="constrained")
            axes = figure.subplots(1, 3)
            for row in rows:
                quantiles = row.get("bearing_quantiles_deg", [])
                if len(quantiles) == 7:
                    axes[0].plot((0, .1, .25, .5, .75, .9, 1), quantiles, label=f"d={row['difficulty']:.2g}")
            axes[1].errorbar([r["difficulty"] for r in rows], [r.get("barrier_mean_m", math.nan) for r in rows],
                yerr=[math.sqrt(r.get("barrier_variance_m2", 0)) for r in rows], fmt=".-", label="Mean +/- SD (m)")
            for field, label in (("clear_fraction", "Clear center approach"), ("all_straight_blocked_fraction", "All straight approaches blocked")):
                axes[2].plot([r["difficulty"] for r in rows], [r.get(field, math.nan) for r in rows], ".-", label=label)
            for axis, title in zip(axes, ("Target-bearing quantiles (deg)", "Barrier spread by difficulty", "Physical blockage fractions")):
                axis.set_title(title, fontsize=9)
                if axis.get_legend_handles_labels()[0]:
                    axis.legend(fontsize=6)
            fields = ("difficulty", "accepted", "rejected", "bearing_within_5deg_fraction", "bearing_left_fraction", "bearing_right_fraction",
                      "clear_fraction", "all_straight_blocked_fraction", "visible_fraction", "feasible_fraction", "min_physical_overlap_m")
            outputs += [_figure(figure, "Accepted seeded layout distributions, not policy capability. The target law stays paired across difficulties; barrier variability and true contact-cone blockage are audited separately."),
                        _table([{k: r.get(k) for k in fields} for r in rows], "Geometry Admission Audit", "Fractions use accepted layouts; rejected proposals are counted separately. Physical overlap is measured before a navigation claim.")]
        images = []
        for example in s.get("examples", [])[:3]:
            path = Path(unit["path"]) / example["path"]
            if _prior._safe(path) and path.is_file() and path.resolve().is_relative_to(Path(unit["path"])):
                href = quote(os.path.relpath(path, snapshot["notebook_directory"]), safe="/.")
                images.append('<figure style="display:inline-block;width:30%;vertical-align:top"><img style="width:100%" src="'
                    + html.escape(href, quote=True) + '"><figcaption>' + html.escape(example.get("label", example["environment"])) + '</figcaption></figure>')
        outputs.append(_html("".join(images) or "<p>Top-down examples pending.</p>",
            "Preselected Initial A / Mid A / Final A top-down examples; diagnostic state is never a policy input. "
            + ("Saved images linked without opening payloads." if images else "Top-down examples pending.")))
        if s.get("rows"):
            outputs.append(_table([{"Physics cases": len(s["rows"]), "Successes": s.get("physics_successes"),
                "Collisions": s.get("physics_collisions")}], "Geometric Controller Feasibility",
                "Preselected development cases only. Geometric controls never become teacher targets or rewards."))
    return outputs


def _fitting_outputs(snapshot):
    from matplotlib.figure import Figure

    fits = sorted((u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "distillation"),
                  key=lambda s: s["settings"].get("hidden_size", s.get("hidden_size")))
    outputs, rows, breakdowns = [], [], []
    signed_errors = {(row["hidden_size"], row["epoch"], row["split"], row["group"]): row["steering_error_mean"]
                     for row in snapshot.get("alignment_rows", [])}
    if fits:
        figure = Figure(figsize=(8, 5), layout="constrained")
        axes = figure.subplots(2, 2)
        for s in fits:
            size = s["settings"].get("hidden_size", s.get("hidden_size"))
            curves = sorted(s["curves"], key=lambda r: r["epoch"])
            for split, style in (("train", "--"), ("validation", "-")):
                axes[0, 0].plot([r["epoch"] for r in curves], [r[split+"_kl"] for r in curves], style, label=f"S{size} {split}")
            for axis, field, label in [(axes[0, 1], "validation_direction_balanced_rmse", f"S{size}")] + [
                (axes[1, int(size == 128)], "validation_"+d+"_agreement", d) for d in ("left", "right", "straight")]:
                axis.plot([r["epoch"] for r in curves], [r.get(field) if r.get(field) is not None else math.nan for r in curves], label=label)
            candidates = {}
            for criterion, candidate in s.get("candidates", {}).items():
                candidates.setdefault(candidate["epoch"], []).append(criterion)
            for epoch, criteria in candidates.items():
                curve = next((r for r in curves if r["epoch"] == epoch), {})
                rows.append({"Student": f"S{size}", "Candidate": " + ".join(criteria), "Epoch": epoch,
                    "Validation KL": curve.get("validation_kl"), "Balanced steering RMSE": curve.get("validation_direction_balanced_rmse"),
                    "Clipping fraction": s.get("clipping_fraction"), "Fit seconds": s.get("seconds")})
                for split in ("train", "validation"):
                    for group in ("left", "right", "straight", "guided", "unguided"):
                        prefix = split+"_"+group+"_"
                        breakdowns.append({"Student": f"S{size}", "Epoch": epoch, "Split": split, "Group": group,
                            "Count / KL": f"{_shown(curve.get(prefix+'count'))} / {_shown(curve.get(prefix+'kl'))}",
                            "Agreement": curve.get(prefix+"agreement"), "Physical steering RMSE (rad)": curve.get(prefix+"steering_rmse"),
                            "Mean steering error (rad)": signed_errors.get((size, epoch, split, group),
                                curve.get(prefix+"steering_error_mean"))})
        for axis, title in zip(axes.flat, ("Equal-history teacher KL", "Physical steering RMSE (balanced)", "S64 directional agreement", "S128 directional agreement")):
            axis.set(title=title, xlabel="Epoch")
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=6)
        outputs += [_figure(figure, "Both sizes share demonstrations and episode-level splits. KL measures teacher imitation, not navigation. "
                    "Balanced RMSE equally averages represented direction-group MSEs before taking a square root; absent groups are unavailable, not zero."),
                    _table(rows, "Fitting Candidates", "Coincident checkpoint candidates are deduplicated. Repeated fitting exposures are not independent histories."),
                    _prior._collapsed([_table(breakdowns, "Direction / Guidance Groups", "Guided and unguided train/validation splits have separate denominators. Controls are probability-weighted, not argmax steering labels.")], "Directional errors / fitting denominators")]
    development, selections = [], []
    for unit in snapshot["units"]:
        s, settings = unit["summary"], unit["summary"]["settings"]
        if s["operation"] in ("teacher_diagnostic", "collection", "development"):
            episodes = s.get("episodes", []) or [e for p in s.get("evaluations", []) for e in p["episodes"]]
            development.append({"Stage": s["operation"], "Hidden size": settings.get("hidden_size"), "Criterion": settings.get("criterion"),
                "Episodes": len(episodes), "Wins": sum(e.get("success") is True for e in episodes),
                "Mean task return": _mean([_task(e) for e in episodes]), "Unique histories": s.get("n"),
                "Seconds": s.get("active_seconds")})
        if s["operation"] == "selection":
            dev = s.get("development", {})
            dev = dev if isinstance(dev, dict) else {}
            selections.append({"Hidden size": s.get("hidden_size", settings.get("hidden_size")),
                "Criterion": s.get("criterion", settings.get("criterion")), "Epoch": s.get("epoch"),
                "Development return": s.get("mean_return", dev.get("mean_return")), "Reason": s.get("reason")})
        if s["operation"] in ("collection", "semantic_features"):
            counts = s.get("teacher_action_counts", {})
            total = sum(counts.values())
            outputs.append(_table([{"Stage": s["operation"], "Valid histories": s.get("unique_histories", s.get("records")),
                "Captures": s.get("captures"), "Train histories": s.get("train_count"), "Validation histories": s.get("validation_count"),
                **{d+" fraction": counts.get(str(i), 0)/total for i, d in enumerate(("left", "right", "straight")) if total}}],
                "Collection / Episode Split", "80/20 split is by episode, not by overlapping history. The teacher action proportions use all retained targets; no success or turn quota is imposed."))
    if development:
        outputs.append(_table(development, "Demonstrations / Development", "Development selects capability before fresh assessment; eight selection layouts do not prove a capacity advantage."))
    if selections:
        outputs.append(_table(selections, "Selected Initialization", "Only the selected student receives G1/G2; the teacher is not an optimal-navigation oracle."))
    return outputs


def _archive_outputs(snapshot):
    from matplotlib.figure import Figure

    outputs = []
    for unit in snapshot["units"]:
        summary = unit["summary"]
        if summary["operation"] != "initial_archive":
            continue
        archive, allocation = summary.get("archive", {}), summary.get("allocation", {})
        figure = Figure(figsize=(7.5, 2.5), layout="constrained")
        axes = figure.subplots(1, 2)
        eigenvalues = archive.get("factor_eigenvalues", [])
        if eigenvalues:
            axes[0].semilogy(range(1, len(eigenvalues)+1), [max(v, 1e-20) for v in eigenvalues], ".-")
        axes[0].set(title="Correlated Fisher spectrum", xlabel="Eigenvalue index", ylabel="Eigenvalue")
        correlated = [allocation.get(name, {}).get("correlated_trace", 0.) for name in ("actor", "critic")]
        residual = [allocation.get(name, {}).get("residual_trace", 0.) for name in ("actor", "critic")]
        axes[1].bar(["Actor", "Critics"], correlated, label="Correlated")
        axes[1].bar(["Actor", "Critics"], residual, bottom=correlated, label="Residual diagonal")
        axes[1].set(title="Initial Fisher allocation", ylabel="Trace")
        axes[1].legend(fontsize=7)
        outputs.append(_figure(figure, "The spectrum is for the low-rank term, not the complete Fisher. "
            "Every unique training history enters the initial archive equally; validation histories are excluded."))
        outputs.append(_table([{"Training histories": summary.get("raw_sum_count"),
            "Initial pi used": summary.get("initial_pi_used"), "Rank": archive.get("rank"),
            "Diagonal relative error": summary.get("diagonal_relative_error"),
            "Negative residual mass": archive.get("negative_residual_mass_before_correction")}],
            "Initial Archive Checks", "The diagonal check measures representation bookkeeping, not accuracy against an oracle Fisher."))
    return outputs


def recording_outputs(snapshot, notebook_directory):
    """Reuse rendered Fix 8 captions and gallery helpers without scanning live logs."""
    groups, outputs = {}, []
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] not in ("collection", "development", "trajectory"):
            continue
        label = ("Teacher" if s["operation"] == "collection" else _prior._stream_name(s["settings"])
                 if s["operation"] == "trajectory" else "S"+str(s["settings"].get("hidden_size")) + " " + str(s["settings"].get("criterion", "")))
        groups.setdefault(label, []).append({**unit, "summary": {**s, "settings": {**s["settings"], "condition": "G"}}})
    active = snapshot["progress"].get("active_progress", {})
    latest, active_unit = active.get("latest_episode"), snapshot["progress"].get("active_unit")
    if isinstance(latest, dict) and latest.get("videos") and active_unit:
        path = Path(active_unit)
        _require(_prior._safe(path) and path.resolve().is_relative_to(Path(snapshot["root"]) / "units"), "unsafe live recording origin")
        groups["Active (provisional)"] = []
    for index, (label, units) in enumerate(groups.items()):
        subset = {**snapshot, "units": units, "progress": snapshot["progress"] if not units else {}, "supplementary_media": []}
        gallery = _prior.recording_outputs(subset, notebook_directory)[0]
        gallery["data"]["text/html"] = gallery["data"]["text/html"].replace("Final means moderate A, not B.", "Final A is Fix 9's blocking endpoint, not Fix 8 moderate A or category B.").replace(
            "<summary>G</summary>", "<summary>"+html.escape(label)+"</summary>").replace("fix8-clip-", f"fix9-{index}-clip-")
        gallery["data"]["text/plain"] = gallery["data"]["text/plain"].replace(" / G / ", " / "+label+" / ")
        outputs.append(gallery)
    return outputs


def result_outputs(snapshot, notebook_directory=None):
    from matplotlib.figure import Figure

    directory = Path(notebook_directory or snapshot["root"])
    snapshot = {**snapshot, "notebook_directory": directory}
    outputs = _geometry_outputs(snapshot) + _fitting_outputs(snapshot) + _archive_outputs(snapshot)
    rows = evaluation_rows(snapshot)
    if rows:
        figure = Figure(figsize=(8, 5), layout="constrained")
        axes = figure.subplots(2, 2, sharey="col")
        for i, environment in enumerate(ENVIRONMENTS):
            for j, metric in enumerate(("task_return", "success")):
                axis = axes[i, j]
                for stream in ("G1", "G2"):
                    points = sorted((r for r in rows if r["Stream"] == stream and r["Environment"] == environment), key=lambda r: r["n"])
                    if points:
                        axis.plot([r["acquired_count"] for r in points], [r[metric] for r in points], ".-", label=stream)
                axis.axvline(768, color="gray", linestyle=":", label="Guidance cutoff")
                axis.set(title=environment.replace("_", " ")+" "+metric.replace("_", " "), xlabel="Unique online acquisitions")
                axis.set_ylabel("Mean task return" if j == 0 else "Success fraction")
                if j:
                    axis.set_ylim(-.05, 1.05)
        axes[0, 0].legend(fontsize=7)
        outputs.append(_figure(figure, "Unassisted capability: the same common four layouts at every checkpoint, including endpoints. "
            "Actual acquisitions include natural overshoot. G1/G2 share one fitted initialization; they are not independent training replicas."))
        outputs += _prior._diagnostic_outputs(snapshot)
    endpoints = endpoint_rows(snapshot)
    if endpoints:
        outputs.append(_table(endpoints, "Eight-Layout Paired Pre/Post Endpoints (Not The Learning Curves)",
            "SE is the sample standard deviation of eight layout-paired return differences divided by sqrt(8). Descriptive 95% intervals use t(7)=2.3646. "
            "They condition on these fitted agents and layouts; independence between layout effects is an assumption, not guaranteed. "
            "Repeated layouts and shared initialization forbid pooling G1/G2 as independent replicas. No FD sample-savings ratio is identified."))
    outputs += recording_outputs(snapshot, directory)
    diagnostics = [{"Operation": u["summary"]["operation"], "Seconds": u["summary"].get("active_seconds")}
                   for u in snapshot["units"]]
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] == "initial_archive" and s.get("archive", {}).get("factor_eigenvalues"):
            figure = Figure(figsize=(6, 2), layout="constrained")
            axis = figure.subplots()
            axis.plot(sorted(s["archive"]["factor_eigenvalues"], reverse=True), ".-")
            axis.set(xlabel="Factor eigenvalue index", ylabel="Eigenvalue of LL^T")
            outputs.append(_prior._collapsed([_figure(figure, "Low-rank factor spectrum, not the full rank-plus-diagonal Fisher spectrum. No matrices loaded."),
                _table([{k: s.get(k) for k in ("raw_sum_count", "initial_pi_used", "diagonal_relative_error")}], "Equal-Weight Fisher Initialization")], "Fisher / numerical health"))
    if diagnostics:
        outputs.append(_prior._collapsed([_table(diagnostics, "Sealed Work")], "Compute / provenance diagnostics"))
    return outputs


def conclusion(snapshot):
    prefix = "Completed." if snapshot["complete"] else "Provisional / incomplete."
    evidence = ("No sealed online-learning trajectories yet." if not _trajectories(snapshot) else
                "Each stream and its paired endpoint effects are reported separately; missing panels are not extrapolated.")
    effects = endpoint_rows(snapshot)
    changes = "; ".join(r["Stream"]+" "+r["Environment"].replace("_", " ")+": "+_shown(r["Paired change"]) for r in effects)
    cost = snapshot["progress"].get("charged_seconds")
    accounting = " Charged active work: " + _shown(cost/3600) + " h." if _number(cost) else ""
    return ("#### Fix 9 Interpretation\n\n" + prefix + " " + evidence + accounting
            + (" Paired eight-layout return changes: " + changes + "." if changes else "")
            + " Teaching quality, teacher imitation and downstream learning "
            "are distinct diagnostics, not interchangeable evidence. Return and success on fixed unassisted panels measure capability; "
            "training return, teacher KL and own-target TD/NLL do not share a common performance scale. "
            "This joint task/feature repair is not factorial attribution, and Fix 8 is historical context, not a matched control.")


def display_progress(snapshot):
    from IPython.display import display
    for output in progress_outputs(snapshot):
        display(output["data"], raw=True)


def display_results(snapshot, notebook_directory=None):
    from IPython.display import display
    for output in result_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def build_notebook(root, notebook=None, base_notebook=None):
    """Explicit refresh only; preserve historical cells, metadata, outputs and theory."""
    import nbformat

    root, output = Path(root), Path(notebook) if notebook is not None else DEFAULT_NOTEBOOK
    snapshot = load_report(root)
    _require(output.suffix == ".ipynb" and _prior._safe(output), "unsafe notebook output")
    _require(not output.resolve().is_relative_to(root.resolve() / "units")
             and not any((p / "COMPLETED").exists() for p in output.resolve().parents), "output is inside immutable artifacts")
    history_path = Path(base_notebook) if base_notebook is not None else root / "history.ipynb"
    _require(output.resolve() not in (history_path.resolve(), (root / "history.ipynb").resolve()), "cannot overwrite history")
    base = next((p for p in (output, history_path, DEFAULT_NOTEBOOK) if p.exists()), None)
    try:
        book = _prior._json(_prior._read(base, _prior.MAX_HISTORY_BYTES), base) if base else dict(nbformat.v4.new_notebook())
    except _prior.ArtifactError as exc:
        raise ArtifactError(str(exc)) from exc
    _require(book.get("nbformat") == 4 and isinstance(book.get("cells"), list), "base must be a v4 notebook")
    history = [c for c in copy.deepcopy(book["cells"]) if not c.get("metadata", {}).get(_TAG)]
    used = {c["id"] for c in history if "id" in c}
    _require(len(used) == sum("id" in c for c in history), "duplicate historical cell ids")

    def own(cell, name):
        identifier = "plan19-phase3-fix9-" + name
        while identifier in used:
            identifier += "-new"
        used.add(identifier)
        cell["id"], cell["metadata"][_TAG] = identifier, True
        return cell

    project = Path(__file__).resolve().parents[2]
    root_expression = (f"parent / {str(root.resolve().relative_to(project))!r}" if root.resolve().is_relative_to(project)
                       else f"Path({str(root.resolve())!r})")
    directory_expression = (f"parent / {str(output.parent.resolve().relative_to(project))!r}"
                           if output.parent.resolve().is_relative_to(project) else f"Path({str(output.parent.resolve())!r})")
    bootstrap = ("from pathlib import Path\nimport sys\nfor parent in (Path.cwd(), *Path.cwd().parents):\n"
        "    if (parent / 'numerical_experiment/picar_spatial_student/report.py').is_file():\n"
        "        if str(parent) not in sys.path:\n            sys.path.insert(0, str(parent))\n        break\n"
        "else:\n    raise RuntimeError('Open from within the project checkout.')\n"
        "from numerical_experiment.picar_spatial_student import report as spatial_report\n"
        f"spatial_snapshot = spatial_report.load_report({root_expression})\n")
    progress = own(nbformat.v4.new_code_cell(bootstrap+"spatial_report.display_progress(spatial_snapshot)", outputs=progress_outputs(snapshot)), "progress")
    intro = own(nbformat.v4.new_markdown_cell("### Phase 3 Fix 9: Diverse Starts And Spatial Features\n\n"
        "Fix 8's initialization favored straight driving (about 81% of targets), its endpoint did not require a blocked route, "
        "and one contextual visual vector may have limited imitation. Fix 9 uses broadly varied target bearings, a genuinely "
        "blocking Final A, spatial frozen features and matched 64/128-wide fitting. Final A now requires navigation, unlike "
        "Fix 8's endpoint. Initial/Final A name task difficulty, not pre/post-learning checkpoints. "
        "The calibrated FD+TD learner, rank-64-plus-diagonal Fisher and reward likelihood remain fixed; no new Fisher estimand is introduced.\n\n"
        "Readiness corrected teacher delegation and a cached image-processor pixel cap before primary collection. "
        "V1/V2 diagnostic artifacts remain preserved; V3 carries their compute costs and records effective image dimensions. "
        "The small students start afresh from the pinned frozen Qwen base; old initialization histories and their archive are excluded."), "intro")
    results = own(nbformat.v4.new_code_cell(bootstrap+f"spatial_report.display_results(spatial_snapshot, {directory_expression})",
                                          outputs=result_outputs(snapshot, output.parent.resolve())), "results")
    position = int(bool(history) and history[0].get("cell_type") == "markdown")
    book["cells"] = history[:position]+[progress]+history[position:]+[intro, results, own(nbformat.v4.new_markdown_cell(conclusion(snapshot)), "conclusion")]
    nbformat.validate(copy.deepcopy(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".spatial-report-", suffix=".ipynb", dir=output.parent)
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
