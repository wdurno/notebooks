"""Concise, sealed-scalar-only reporting for the current-context Fix12 repair."""

from __future__ import annotations

import copy
import html
import json
import os
from pathlib import Path
import tempfile

from numerical_experiment.picar_action_delivery import report as _delivery


VERSION = "plan19-phase3-fix12-current-v1"
_TAG = "plan19_phase3_fix12_current"
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "cache/numerical_experiment/picar/phase3/current-context-fix12-v1"
NOTEBOOK = DEFAULT_NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
OPERATIONS = ("software", "feature_contract", "distillation", "selection", "features",
              "initial_fit", "initial_archive", "readiness", "baseline", "trajectory",
              "calibration", "selection_online", "final_audit", "readiness_failure")
MAX_TABLE_ROWS, MAX_TABLE_COLUMNS, MAX_TEXT = 16, 8, 160
MAX_CURVE_ROWS = 1000
# Twelve trajectory summaries exceed 200 MiB; retain the shared finite quota.
MAX_TOTAL_BYTES = _delivery.MAX_TOTAL_BYTES
MAX_PROGRESS_BYTES, MAX_HISTORY_BYTES = _delivery.MAX_PROGRESS_BYTES, _delivery.MAX_HISTORY_BYTES
ArtifactError = _delivery.ArtifactError
_require, _safe, _read, _json = _delivery._require, _delivery._safe, _delivery._read, _delivery._json
_number, _shown, _html, _figure = _delivery._number, _delivery._shown, _delivery._html, _delivery._figure
ENVIRONMENTS, CHECKPOINTS = _delivery.ENVIRONMENTS, _delivery.CHECKPOINTS


def _table(rows, title, note=""):
    """Bound both axes and exclude nested payloads, including JSON-valued text."""
    columns, bounded = [], []
    for row in rows[:MAX_TABLE_ROWS]:
        clean = {}
        for key, value in row.items():
            if isinstance(value, (dict, list)) or (isinstance(value, str)
                    and value.lstrip().startswith(("{", "["))):
                continue
            if key not in columns:
                if len(columns) == MAX_TABLE_COLUMNS:
                    continue
                columns.append(key)
            clean[str(key)[:MAX_TEXT]] = value[:MAX_TEXT] if isinstance(value, str) else value
        bounded.append(clean)
    if len(rows) > MAX_TABLE_ROWS:
        note += f" Showing {MAX_TABLE_ROWS} of {len(rows)} rows; details in artifacts."
    return _delivery._table(bounded, title, note)


def _validate(summary, config):
    _delivery._schema(summary, required=True)
    operation, settings = summary.get("operation"), summary.get("settings")
    _require(operation in OPERATIONS and isinstance(settings, dict), "invalid operation/settings")
    _require(config.get("operation") == operation and config.get("settings") == settings,
             "summary/config operation/settings mismatch")
    _require("passed" not in summary or type(summary["passed"]) is bool, "passed must be Boolean")
    # Here selection chooses the initialization epoch, not an online STM recipe.
    if operation in _delivery.OPERATIONS and operation != "selection":
        _delivery._summary(summary, config)
    elif operation == "readiness_failure":
        _delivery._summary({**summary, "operation": "readiness"}, {**config, "operation": "readiness"})
        _require(summary.get("passed") is False, "readiness_failure must report a failed gate")
    if operation == "selection":
        _require("epoch" not in summary or _delivery._count(summary["epoch"]), "invalid initialization epoch")
        _require("validation_kl" not in summary or _number(summary["validation_kl"]), "invalid initialization validation KL")
    if operation == "distillation":
        for key in ("train_count", "validation_count"):
            _require(_delivery._count(summary.get(key)) and summary[key] > 0, "positive " + key + " required")
        curves = _curves(summary.get("curves"), sealed=True)
        epochs = [row["epoch"] for row in curves]
        selected = summary.get("selected_epoch")
        _require(_delivery._count(selected) and selected in epochs, "selected_epoch must have a saved curve")
        for row in curves:
            for split in ("train", "validation"):
                _require(row.get(split + "_count", summary[split + "_count"]) == summary[split + "_count"],
                         "fitting curve denominator changed")
    for episode in summary.get("episode_summaries", []):
        _require(isinstance(episode, dict), "episode summary must be an object")
        try:
            _delivery._old._episode(episode)
        except ValueError as exc:
            raise ArtifactError(str(exc)) from exc


def _curves(value, sealed=False):
    curves = _delivery._rows(value, "distillation curves")
    _require(len(curves) <= MAX_CURVE_ROWS and (bool(curves) or not sealed), "distillation curve bound/empty")
    epochs = [row.get("epoch") for row in curves]
    _require(all(_delivery._count(e) for e in epochs) and len(set(epochs)) == len(epochs),
             "invalid/duplicate curve epochs")
    for row in curves:
        for key, value in row.items():
            if key.startswith(("train_", "validation_")):
                _require(value is None or _number(value), "invalid scalar curve metric: " + key)
        if sealed:
            _require(all(_number(row.get(split + "_kl")) for split in ("train", "validation")),
                     "finite train/validation KL required")
    return curves


def load_report(root=DEFAULT_ROOT):
    """Verify scalar seals only; never open models, journals, checkpoints or media."""
    root, total = Path(root), 0
    _require(_safe(root) and (not root.exists() or root.is_dir()), "unsafe campaign root")

    def read(path, limit=_delivery.MAX_JSON_BYTES, nodes=None):
        nonlocal total
        data = _read(path, limit)
        total += len(data)
        _require(total <= MAX_TOTAL_BYTES, "total scalar artifact bound exceeded")
        return data, _json(data, path, nodes)

    path = root / "progress.json"
    progress = read(path, MAX_PROGRESS_BYTES)[1] if path.exists() else {}
    _delivery._schema(progress)
    for field in ("charged_seconds", "max_hours"):
        _require(field not in progress or (_number(progress[field]) and progress[field] >= 0),
                 "invalid progress." + field)
    for field in ("completed_units", "completed_trajectories", "planned_trajectories"):
        _require(field not in progress or _delivery._count(progress[field]), "invalid progress." + field)
    _require(isinstance(progress.get("active_progress", {}), dict), "active_progress must be an object")
    active = progress.get("active_progress", {})
    if progress.get("active_unit") is not None:
        _require(isinstance(progress["active_unit"], str), "invalid active unit path")
        child = Path(progress["active_unit"])
        child = child if child.is_absolute() else root / child
        _require(_safe(child) and child.resolve().parent == root.resolve() / "units", "unsafe active unit path")
        preview = child / "progress.json"
        if not (child / "COMPLETED").exists() and preview.exists():
            active = {**active, **read(preview, MAX_PROGRESS_BYTES)[1]}
    if "curves" in active:
        _curves(active["curves"])
    units, pending = [], []
    if (root / "units").exists():
        for child in _delivery._children(root / "units"):
            if not child.is_dir():
                continue
            _require(len(units) + len(pending) < _delivery.MAX_UNITS, "unit count bound exceeded")
            if not (child / "COMPLETED").exists():
                pending.append(child.name)
                continue
            config, summary, seal = _delivery._sealed_unit(child, read)
            _validate(summary, config)
            units.append({"name": child.name, "path": str(child.resolve()), "config": config,
                          "summary": summary, "seal": seal})
    snapshot = {"root": str(root.resolve()), "progress": progress, "active_progress": active,
                "units": units, "pending": pending}
    budget_path = root / "reporting/budget30-two-replicas-v1/protocol.json"
    if budget_path.exists():
        budget = read(budget_path, 64*1024)[1]
        _delivery._schema(budget, required=True)
        _require(budget.get("version") == "plan19-fix12-current-budget30-two-replicas-v1"
                 and budget.get("scientific_version") == VERSION
                 and budget.get("original_ceiling_hours") == 24.
                 and budget.get("absolute_ceiling_hours") == 30.
                 and budget.get("scientific_hard_stop_hours") == 29.
                 and budget.get("closeout_reserve_hours") == 1.
                 and budget.get("required_assessment_replicas") == 2
                 and budget.get("one_replica_fallback") is False,
                 "invalid two-replica operational budget")
        snapshot["operational_budget"] = budget
    budget_path = root / "reporting/budget35-two-replicas-v1/protocol.json"
    if budget_path.exists():
        budget = read(budget_path, 64*1024)[1]
        _delivery._schema(budget, required=True)
        _require("operational_budget" in snapshot
                 and budget.get("version") == "plan19-fix12-current-budget35-two-replicas-v1"
                 and budget.get("scientific_version") == VERSION
                 and budget.get("supersedes") == snapshot["operational_budget"]["version"]
                 and budget.get("original_ceiling_hours") == 24.
                 and budget.get("previous_ceiling_hours") == 30.
                 and budget.get("absolute_ceiling_hours") == 35.
                 and budget.get("scientific_hard_stop_hours") == 34.
                 and budget.get("closeout_reserve_hours") == 1.
                 and budget.get("required_assessment_replicas") == 2
                 and budget.get("one_replica_fallback") is False,
                 "invalid 35-hour operational budget")
        snapshot["operational_budget"] = budget
    for token_version in ("v1", "v2"):
        token_path = root / f"diagnostics/tokens4096-{token_version}"
        if not (token_path / "COMPLETED").exists():
            continue
        _, token_audit, _ = _delivery._sealed_unit(token_path, read)
        _require(token_audit.get("version") == "plan19-fix12-current-tokens4096-" + token_version
                 and type(token_audit.get("passed")) is bool
                 and token_audit.get("input_truncation") is False
                 and token_audit.get("previously_accepted_inputs_unchanged") is True,
                 "invalid token allowance audit")
        snapshot["token_allowance"] = token_audit
    streams = _units(snapshot, "trajectory")
    identities = [(u["summary"]["settings"]["phase"], u["summary"]["settings"]["replica"],
                   u["summary"]["settings"]["condition"], u["summary"]["settings"].get("variant", "default"),
                   json.dumps(u["summary"]["settings"]["recipe"], sort_keys=True)) for u in streams]
    _require(len(identities) == len(set(identities)), "duplicate trajectory identity")
    finished = [u for u in streams if _delivery._old._finished(u)]
    snapshot["completed_trajectories"] = len(finished)
    snapshot["planned_trajectories"] = progress.get("planned_trajectories")
    operations = {u["summary"]["operation"] for u in units}
    selections = _units(snapshot, "selection_online")
    _require(len(selections) <= 1, "multiple online selections")
    replicas = selections[0]["summary"].get("assessment_replicas") if selections else None
    _require(replicas is None or (type(replicas) is int and replicas in (0, 1, 2)), "invalid assessment allocation")
    _require("operational_budget" not in snapshot or replicas in (None, 2),
             "assessment allocation conflicts with required two-replica scope")
    development = {u["summary"]["settings"]["condition"] for u in finished
                   if u["summary"]["settings"]["phase"] == "development"}
    fresh = {(u["summary"]["settings"]["replica"], u["summary"]["settings"]["condition"]) for u in finished
             if u["summary"]["settings"]["phase"] == "assessment"}
    snapshot["complete"] = (progress.get("status") == "completed" and not pending
        and set(OPERATIONS) - {"readiness_failure"} <= operations
        and replicas in (1, 2) and fresh == {(r, c) for r in range(replicas) for c in ("R", "O", "F")}
        and {"R", "A1-off", "A2-off", "H1-off", "H2-off", "F"} <= development
        and bool(streams) and len(finished) == len(streams) == progress.get("planned_trajectories")
        and len(finished) == progress.get("completed_trajectories")
        and len(units) == progress.get("completed_units")
        and snapshot.get("token_allowance", {}).get("passed", True)
        and all(any(u["summary"].get("passed") is True for u in _units(snapshot, op))
                for op in ("feature_contract", "readiness", "final_audit"))
        and not any(u["summary"].get("passed") is False for u in units))
    return snapshot


def _units(snapshot, operation):
    return [u for u in snapshot["units"] if u["summary"]["operation"] == operation]


def progress_outputs(snapshot):
    p = snapshot["progress"]
    charged = p.get("charged_seconds")
    budget = snapshot.get("operational_budget", {})
    ceiling = budget.get("absolute_ceiling_hours", p.get("max_hours"))
    note = (f"Charged / max hours: {_shown(charged / 3600 if charged is not None else None)} / "
            f"{_shown(ceiling)}. Current stage: {_shown(p.get('stage', 'not started'))}; "
            f"status: {_shown(p.get('status', 'missing / incomplete'))}. "
            f"Completed: {len(snapshot['units'])} sealed units; "
            f"{snapshot['completed_trajectories']} / {_shown(snapshot['planned_trajectories'])} trajectories. "
            f"Unsealed units: {len(snapshot['pending'])}. Live progress is provisional, not evidence.")
    if budget:
        note += " Authorized scope: two fresh paired R/O/F replicas; no one-replica fallback. One hour reserved for closeout."
    token = snapshot.get("token_allowance")
    if token:
        note += (f" Learner input allowance repaired: 2048 to 4096 tokens, without truncation; "
                 f"saved-history latency check {'passed' if token['passed'] else 'FAILED'} "
                 f"(p95 {_shown(token.get('service_p95_seconds'))} s, "
                 f"p99 {_shown(token.get('service_p99_seconds'))} s). "
                 "Earlier accepted inputs and initialization are unchanged; live watchdogs remain active.")
        if token.get("version", "").endswith("-v2"):
            note += " Frozen reward evaluator retains its original 2048-token allowance."
    active = snapshot.get("active_progress", p.get("active_progress", {}))
    scalars = {k: active[k] for k in ("stage", "n", "epoch", "cursor", "total", "episodes", "train_count", "validation_count") if k in active}
    outputs = [_html("<h4>Progress</h4><p>" + html.escape(note) + "</p>", note)] + (
        [_table([scalars], "Active (unsealed)")] if scalars else [])
    curves = active.get("curves", [])
    if curves and not _units(snapshot, "distillation"):
        from matplotlib.figure import Figure

        fig = Figure(figsize=(7, 2.5), layout="constrained")
        axis = fig.subplots()
        for split, style in (("train", "--"), ("validation", "-")):
            points = sorted((r for r in curves if _number(r.get(split + "_kl"))), key=lambda r: r["epoch"])
            if points:
                axis.plot([r["epoch"] for r in points], [r[split + "_kl"] for r in points], style, label=split)
        axis.set(xlabel="Epoch", ylabel="Teacher forward KL (unsealed)")
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
        outputs.append(_figure(fig, "Provisional active fitting curves from scalar progress.json, not a selected or sealed fit."))
    return outputs


def _readiness(snapshot):
    return [u for u in snapshot["units"] if u["summary"]["operation"] in ("readiness", "readiness_failure")]


def conclusion(snapshot):
    failures = [u for u in _readiness(snapshot) if u["summary"].get("passed") is False]
    if failures:
        s = failures[-1]["summary"]
        count, target = s.get("episodes"), s.get("planned_episodes", 24)
        return (f"Readiness FAILED ({_shown(count)} of {_shown(target)} episodes saved). "
                "Learning remains held for engineering review; this is not a negative STM/FD result.")
    if any(u["summary"].get("passed") is False for u in snapshot["units"]):
        return "A sealed check FAILED; campaign incomplete. See stage evidence; missing results are not failures."
    if snapshot["complete"]:
        return "Complete. Paired layout uncertainty conditions on each trained agent, not a population of agents."
    if snapshot["progress"].get("status") == "failed":
        return "Run FAILED (unsealed operational status); missing scientific evidence remains pending. No sealed gate failure is inferred."
    return "Incomplete: missing/unsealed measurements remain pending; no readiness or learning claim is inferred."


def _fitting_outputs(snapshot):
    fits = _units(snapshot, "distillation")
    if not fits:
        return []
    from matplotlib.figure import Figure

    kl, alignment = Figure(figsize=(7, 2.6), layout="constrained"), Figure(figsize=(7, 2.6), layout="constrained")
    ka, aa = kl.subplots(), alignment.subplots()
    rows, directions, has_direction = [], [], False
    for unit in fits:
        s = unit["summary"]
        curves = sorted(s["curves"], key=lambda r: r["epoch"])
        selected = next(r for r in curves if r["epoch"] == s["selected_epoch"])
        rows.append({"Fit": unit["name"], "Train": s["train_count"], "Validation": s["validation_count"],
                     "Selected epoch": s["selected_epoch"], "Train KL": selected["train_kl"],
                     "Validation KL": selected["validation_kl"]})
        for split, style in (("train", "--"), ("validation", "-")):
            ka.plot([r["epoch"] for r in curves], [r[split + "_kl"] for r in curves], style,
                    label=f"{unit['name']} {split}")
        ka.plot(s["selected_epoch"], selected["validation_kl"], "o", color="black")
        for direction in ("left", "right", "straight"):
            prefix = "validation_" + direction + "_"
            points = [r for r in curves if _number(r.get(prefix + "agreement"))]
            if points:
                has_direction = True
                aa.plot([r["epoch"] for r in points], [r[prefix + "agreement"] for r in points],
                        label=f"{unit['name']} {direction}")
                directions.append({"Fit": unit["name"], "Held-out direction": direction,
                    "Count": selected.get(prefix + "count"), "Agreement": selected.get(prefix + "agreement"),
                    "Steering RMSE (rad)": selected.get(prefix + "steering_rmse")})
    ka.set(xlabel="Epoch", ylabel="Teacher forward KL")
    ka.legend(fontsize=6)
    outputs = [_table(rows, "Initialization Refit"), _figure(kl,
        "Saved-history refit: train/validation KL; dots mark selected epochs. No new teacher collection.")]
    if has_direction:
        aa.set(xlabel="Epoch", ylabel="Held-out directional agreement", ylim=(0, 1))
        aa.legend(fontsize=6)
        outputs.extend([_figure(alignment, "Held-out directional alignment; validation also selects the epoch, not an untouched test."),
                        _table(directions, "Selected Directional Alignment", "Each direction has its own denominator.")])
    return outputs


def _readiness_outputs(snapshot):
    units = _readiness(snapshot)
    if not units:
        return []
    rows = []
    for unit in units:
        s = unit["summary"]
        rows.append({"Unit": unit["name"], "Gate": "PASSED" if s.get("passed") is True else
                     "FAILED" if s.get("passed") is False else "not certified",
                     "Episodes": s.get("episodes"), "Service p95 (s)": s.get("service_p95_seconds"),
                     "Service p99 (s)": s.get("service_p99_seconds"), "Fallback fraction": s.get("fallback_fraction"),
                     "Longest streak": s.get("maximum_fallback_streak")})
    outputs = [_table(rows, "Runtime Readiness", "Engineering evidence, not student navigation quality. "
        "A separately sealed early failure does not complete the 24-episode positive panel.")]
    if any(_number(r.get("Service p95 (s)")) or _number(r.get("Fallback fraction")) for r in rows):
        from matplotlib.figure import Figure

        fig = Figure(figsize=(8, 2.6), layout="constrained")
        timing, fallback = fig.subplots(1, 2)
        for index, row in enumerate(rows):
            for field, marker in (("Service p95 (s)", "o"), ("Service p99 (s)", "x")):
                if _number(row[field]):
                    timing.plot(index, row[field], marker, color="#0072b2" if marker == "o" else "#cc6677",
                                label=field if index == 0 else None)
            if _number(row["Fallback fraction"]):
                fallback.bar(index, 100 * row["Fallback fraction"], color="#009e73")
        timing.axhline(.95, color="#777777", linestyle=":", label="p95 allowance 0.95 s")
        timing.axhline(1., color="#444444", linestyle="--", label="p99 <1 s")
        fallback.axhline(1., color="#444444", linestyle="--", label="fallback <=1%")
        for axis in (timing, fallback):
            axis.set(xticks=range(len(rows)), xticklabels=[r["Unit"][:35] for r in rows])
            axis.tick_params(axis="x", labelrotation=15, labelsize=6)
            axis.legend(fontsize=6)
        timing.set(ylabel="Service wall seconds")
        fallback.set(ylabel="Nonstartup fallback (%)")
        outputs.append(_figure(fig, "Sealed runtime summaries; forced fallback is not a learned stop. Longest streak must remain <3."))
    return outputs


def _online_outputs(snapshot):
    rows = _delivery.evaluation_rows(snapshot)
    if not rows:
        return []
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 2.7), layout="constrained")
    for axis, environment in zip(fig.subplots(1, 2), ENVIRONMENTS):
        for name in sorted({r["Unit"] for r in rows}):
            points = sorted((r for r in rows if r["Unit"] == name and r["Environment"] == environment),
                            key=lambda r: r["n"])
            if points:
                first = points[0]
                axis.plot([r["acquired_count"] for r in points], [r["task_return"] for r in points], ".-",
                          color=_delivery.COLORS[first["Condition"]],
                          label=f"{first['Condition']} {first['Phase']} r{first['Replica']}")
        axis.set(title=environment, xlabel="New physical acquisitions", ylabel="Raw return (common four)")
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=6)
    outputs = [_figure(fig, "Online returns: common-four layouts per trajectory; no pooling of frames or agents.")]
    contrasts = _delivery.contrast_rows(snapshot)
    if contrasts:
        outputs.append(_table(contrasts, "Fresh Paired Endpoints",
            "Eight paired layouts per online seed; SE is layout uncertainty conditional on the trained agents."))
    return outputs


def result_outputs(snapshot, notebook_directory=None):
    directory = Path(notebook_directory or snapshot["root"])
    rows, missing = [], []
    fields = {"distillation": ("selected_epoch",), "selection": ("epoch",),
              "initial_archive": ("diagonal_relative_error", "initial_pi_used"),
              "calibration": ("selected_shape",), "selection_online": ("selected_shape", "assessment_replicas")}
    for operation in OPERATIONS:
        units = _units(snapshot, operation)
        if not units:
            if operation != "readiness_failure":
                missing.append(operation)
            continue
        states = [u["summary"].get("passed") for u in units]
        latest = units[-1]["summary"]
        detail = "; ".join(key + "=" + _shown(latest[key]) for key in fields.get(operation, ())
                           if key in latest and not isinstance(latest[key], (dict, list)))
        rows.append({"Stage": operation, "Sealed": len(units), "Result": detail,
                     "Check": "FAILED" if False in states else "PASSED" if all(s is True for s in states)
                     else "saved (not a gate claim)"})
    outputs = [_html("<p>" + html.escape(conclusion(snapshot)) + "</p>", conclusion(snapshot))]
    if rows:
        outputs.append(_table(rows, "Sealed Evidence"))
    if missing:
        note = "Pending sealed evidence: " + ", ".join(missing) + "."
        outputs.append(_html("<p>" + html.escape(note) + "</p>", note))
    contracts = _units(snapshot, "feature_contract")
    if contracts:
        outputs.append(_table([{"Unit": u["name"], "Live/offline passed": u["summary"].get("passed"),
            "Histories": u["summary"].get("histories"), "Max feature difference": u["summary"].get("feature_max")}
            for u in contracts], "New Feature Contract", "Live/offline equivalence only; no old-weight output parity claim."))
    outputs.extend(_fitting_outputs(snapshot))
    outputs.extend(_readiness_outputs(snapshot))
    outputs.extend(_online_outputs(snapshot))
    links = [_delivery._artifact_link(Path(snapshot["root"]) / "progress.json", directory, "Live progress (unsealed)")]
    for unit in snapshot["units"]:
        links.append(_delivery._artifact_link(Path(unit["path"]) / "summary.json", directory, unit["name"] + "/summary.json"))
    outputs.append(_html("<details><summary>Artifact details</summary>" + "<br>".join(filter(None, links)) + "</details>",
                         "Details: linked sealed summary.json artifacts; live progress is unsealed."))
    return outputs


def recording_outputs(snapshot, notebook_directory):
    """Reuse saved links, grouped outcome/environment/condition, at most three per leaf."""
    tree = {}
    baselines = {(u["summary"]["settings"].get("phase"), u["summary"]["settings"].get("replica")): u
                 for u in _units(snapshot, "baseline")}
    for unit in snapshot["units"]:
        s, settings = unit["summary"], unit["summary"]["settings"]
        if s["operation"] not in ("trajectory", "baseline", "readiness", "readiness_failure"):
            continue
        origin = Path(unit["path"])
        if s.get("source_unit") and (s.get("early_failure") or s["operation"] == "readiness_failure"):
            source = Path(s["source_unit"])
            _require(_safe(source) and source.resolve().parent == Path(snapshot["root"]) / "units",
                     "unsafe diagnostic recording origin")
            origin = source.resolve()
        saved = s.get("episodes")
        saved = saved if isinstance(saved, list) else s.get("episode_summaries", [])
        for panel, episodes in [(None, saved)] + [(p, p["episodes"]) for p in _delivery._panels(s)]:
            base = origin
            if s["operation"] == "trajectory" and panel is not None and panel["n"] == 0:
                baseline = baselines.get((settings.get("phase"), settings.get("replica")))
                if baseline:
                    base = Path(baseline["path"])
            for episode in episodes:
                outcome = "success" if episode.get("success") is True else "failure" if episode.get("success") is False else "unknown"
                environment = str((panel or {}).get("environment", episode.get("environment", "unknown")))
                condition = str(settings.get("condition", episode.get("condition", s["operation"])))
                links = []
                for video in (episode.get("videos") or [])[:4]:
                    path = Path(video["path"])
                    path = path if path.is_absolute() else base / path
                    if _safe(path) and path.resolve().is_relative_to(base.resolve()):
                        link = _delivery._artifact_link(path, notebook_directory, str(video.get("view", "camera + top-down")))
                        if link:
                            links.append(link)
                if links:
                    leaf = tree.setdefault(outcome, {}).setdefault(environment, {}).setdefault(condition, [])
                    leaf.append((not bool(episode.get("preselected")), str(episode.get("episode_id", episode.get("seed", "episode"))), links))

    def render(node):
        if isinstance(node, list):
            unique = {}
            for item in sorted(node):
                unique.setdefault(tuple(item[2]), item)
            items, remaining = [], 3
            for _, label, links in sorted(unique.values()):
                chosen = links[:remaining]
                if not chosen:
                    break
                items.append("<li>" + html.escape(label) + ": " + "; ".join(chosen) + "</li>")
                remaining -= len(chosen)
            return "<ul>" + "".join(items) + "</ul>"
        return "".join("<details><summary>" + html.escape(key) + "</summary>" + render(value) + "</details>"
                       for key, value in sorted(node.items()))

    note = ("Saved recordings only; at most three links per outcome/environment/condition. "
            "Descriptive examples, not success-rate estimates. Readiness clips are timing diagnostics.")
    return [_html("<details><summary>Recordings</summary><p>" + note + "</p>" +
                  (render(tree) if tree else "<p>No recorded examples.</p>") + "</details>", note)]


def display_progress(snapshot):
    from IPython.display import display
    for output in progress_outputs(snapshot):
        display(output["data"], raw=True)


def display_results(snapshot, notebook_directory=None):
    from IPython.display import display
    for output in result_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def display_recordings(snapshot, notebook_directory):
    from IPython.display import display
    for output in recording_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def build_notebook(root, notebook, *, base_notebook=None):
    """Append this section after history, or replace only its own tagged cells."""
    import nbformat

    root, output = Path(root), Path(notebook)
    snapshot = load_report(root)
    history = Path(base_notebook) if base_notebook is not None else root / "history.ipynb"
    _require(output.suffix == ".ipynb" and _safe(output), "unsafe notebook output")
    _require(not output.resolve().is_relative_to(root.resolve() / "units")
             and not any((p / "COMPLETED").exists() for p in output.resolve().parents), "output is inside immutable artifacts")
    _require(output.resolve() not in (history.resolve(), (root / "history.ipynb").resolve()), "cannot overwrite history snapshot")
    base = next((p for p in (output, history) if p.exists()), None)
    book = _json(_read(base, MAX_HISTORY_BYTES), base, _delivery.MAX_LARGE_NODES) if base else dict(nbformat.v4.new_notebook())
    _require(book.get("nbformat") == 4 and isinstance(book.get("cells"), list), "base must be a v4 notebook")
    _require(all(isinstance(c, dict) and isinstance(c.get("metadata", {}), dict) for c in book["cells"]), "invalid notebook cells")
    ids = [c["id"] for c in book["cells"] if not c.get("metadata", {}).get(_TAG) and "id" in c]
    _require(len(ids) == len(set(ids)), "duplicate historical cell ids")
    used = set(ids)

    def own(cell, name):
        identifier = "plan19-fix12-current-" + name
        while identifier in used:
            identifier += "-new"
        used.add(identifier)
        cell["id"], cell["metadata"][_TAG] = identifier, True
        return cell

    def expression(path):
        path = path.resolve()
        return f"parent / {str(path.relative_to(PROJECT))!r}" if path.is_relative_to(PROJECT) else f"Path({str(path)!r})"

    bootstrap = ("from pathlib import Path\nimport sys\nfor parent in (Path.cwd(), *Path.cwd().parents):\n"
        "    if (parent / 'numerical_experiment/picar_current_context/report.py').is_file():\n"
        "        if str(parent) not in sys.path:\n            sys.path.insert(0, str(parent))\n        break\n"
        "else:\n    raise RuntimeError('Open from within the project checkout.')\n"
        "from numerical_experiment.picar_current_context import report as current_report\n"
        f"current_snapshot = current_report.load_report({expression(root)})\n")
    intro = ("### Phase 3 Fix12: Current-Context Runtime Repair\n\n"
        "The old runtime recomputed four historical language prefills and failed sustained action delivery; "
        "that failed gate and its outputs remain above, unchanged. The newly authorized representation uses "
        "one current language prefill plus four visual frames. The LSTM still resets at each four-frame window; "
        "persistent cross-decision state remains deferred.\n\n"
        "No new teacher collection: reuse 3361 training and 751 validation saved histories. Refit initialization "
        "and recompute the uniform initial Fisher at the accepted fit. Feature-contract checks test live/offline "
        "equivalence of the new representation, not output parity with old weights. Runtime readiness precedes "
        "renewed learning. Only sealed summaries below are evidence; checkpoint/model loading and training are never reporting steps.")
    cells = [own(nbformat.v4.new_markdown_cell(intro), "intro"),
        own(nbformat.v4.new_code_cell(bootstrap + "current_report.display_progress(current_snapshot)",
            outputs=progress_outputs(snapshot)), "progress"),
        own(nbformat.v4.new_code_cell(bootstrap + f"current_report.display_results(current_snapshot, {expression(output.parent)})",
            outputs=result_outputs(snapshot, output.parent.resolve())), "results"),
        own(nbformat.v4.new_code_cell(bootstrap + f"current_report.display_recordings(current_snapshot, {expression(output.parent)})",
            outputs=recording_outputs(snapshot, output.parent.resolve())), "recordings")]
    result, index, last = [], 0, None
    for cell in book["cells"]:
        if cell.get("metadata", {}).get(_TAG):
            if index < len(cells):
                result.append(cells[index])
                index += 1
            last = len(result)
        else:
            result.append(cell)
    at = len(result) if last is None else last
    result[at:at] = cells[index:]
    book["cells"] = result
    nbformat.validate(copy.deepcopy(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".current-context-report-", suffix=".ipynb", dir=output.parent)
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
