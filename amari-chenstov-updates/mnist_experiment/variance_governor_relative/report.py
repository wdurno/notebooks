"""Render Plan 20 Fix 2 from committed scalar artifacts, without running inference."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

import nbformat
import numpy as np

from mnist_experiment.variance_governor_stm import report as fix1
from mnist_experiment.variance_governor_stm.report import (
    _comparison, _finite, _mapping, _number, _rows, _table, _text,
)
from . import PROTOCOL

TAG = "plan20_fix2_relative_spectral"
PREFIX = "plan20-fix2-relative-spectral-"
RELATIVE = "Relative G"
POLICIES = ("R", "F", "Frozen", "K8", RELATIVE)
COUNTS = (0, 1, 2, 4, 8, 16, 32, 64, 108)
COLORS = dict(zip(POLICIES, ("#525252", "#16749c", "#9a6013", "#23836b", "#a52f65")))
PRIMARY = (("F", RELATIVE), ("Frozen", RELATIVE), ("K8", RELATIVE))
REFERENCE = tuple(("R", policy) for policy in POLICIES[1:])
EFFECTS = PRIMARY + (("Frozen", "K8"), ("F", "K8"), ("F", "Frozen")) + REFERENCE
INVERSES = PRIMARY + REFERENCE


def owned(cell):
    return cell.get("metadata", {}).get(TAG) is True or cell.get("id", "").startswith(PREFIX)


def _cell(name, source):
    return nbformat.v4.new_markdown_cell(source, id=PREFIX + name,
                                       metadata={TAG: True, "tags": ["Fix2"]})


def _figure(name, title, draw):
    rendered = fix1._figure_cell(name, title, draw)
    cell = _cell(name, rendered.source)
    cell.attachments = rendered.attachments
    return cell


def _mean(values):
    values = [v for v in values if _finite(v)]
    return float(np.mean(values)) if values else None


def _progress(progress, root):
    warnings = progress.get("warnings") or []
    if isinstance(warnings, str):
        warnings = [warnings]
    if not isinstance(warnings, (list, tuple)):
        raise ValueError("progress warnings must be a list or text")
    replicas = progress.get("replicas")
    replicas = replicas if isinstance(replicas, Mapping) else {}
    paths = progress.get("complete_paths", progress.get("completed_fresh_paths"))
    complete = progress.get("complete_fresh_blocks", replicas.get("complete", replicas.get("completed")))
    planned = progress.get("planned_fresh_blocks", replicas.get("planned"))
    forecast = progress.get("forecast_scope", "remaining compute forecast")
    status = progress.get("status", "pending")
    return _cell("progress", "# Plan 20 Fix 2: Relative Spectral Governance\n\n"
        f"**{_text(status)}** | {_text(progress.get('stage', 'Not started'))} | "
        f"Current: {_text(progress.get('current') or 'Not active')}; "
        f"novel grids on current path: {_number(progress.get('novel_count'))}.\n\n"
        f"Fresh paths: **{_number(paths)}/{_number(progress.get('planned_paths'))}**. "
        f"Paired blocks: **{_number(complete)}/{_number(planned)}**. "
        f"All completed paths: {_number(progress.get('completed_paths'))}. "
        f"Charged: {_number(progress.get('charged_hours'))} h; "
        f"remaining allowance: {_number(progress.get('remaining_hours'))} h; "
        f"{_text(forecast)}: {_number(progress.get('forecast_hours'))} h.\n\n"
        f"Run: {_text(str(root) if root is not None else None)}. "
        f"Last artifact: {_text(progress.get('heartbeat'))}; "
        f"report updated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}. "
        f"Reason: {_text(progress.get('reason') or 'None')}.\n\n"
        + ("Warnings: " + "; ".join(_text(w) for w in warnings) if warnings else "No warnings recorded.")
        + ("\n\nPartial results from committed artifacts only." if status != "completed" else "\n\nCommitted artifacts only.")
        + " The original and Fix 1 cells below are preserved.")


def _historical(data):
    if not data:
        return "Historical Absolute G: no archived summary supplied."
    count = data.get("pairs")
    reference = _mapping(data.get("replay_reference"), "historical R inverse point")
    replay = (f"Against its original R, the archived point match was {_number(reference.get('matching_budget'))} "
              f"novel grids (f={_number(reference.get('f'))}, q={_number(reference.get('q'))}, "
              f"S={_number(reference.get('S'))}). " if reference.get("status") == "valid" else "")
    return ("**Historical Absolute G (Fix 1 only).** Its original paired F-minus-Absolute-G "
            f"novel budget gain was {fix1._effect(data.get('gain'), count)} squared px per landmark "
            f"({_number(count)} pairs). STM froze on {_number(data.get('frozen_percent'))}% of fits; "
            f"{_number(data.get('infeasible_percent'))}% were infeasible. Source: {_text(data.get('source'))}. "
            + replay +
            "Original paired F and R context stays in Fix 1; no historical trajectories enter Fix 2 inference.")


def _settings(settings, historical):
    recorded = {r.get("policy"): r for r in _rows(settings, "settings")}
    rules = ("All open, no FD", "All 108, unrestricted FD", "0, both STM factors retained",
             "Leading 8 modes each fit", "Largest feasible spectral prefix each fit")
    rows = [[p, rule, _number(recorded.get(p, {}).get("c_s")),
             _number(recorded.get(p, {}).get("fd_strength"))] for p, rule in zip(POLICIES, rules)]
    return _cell("settings", "## Fix 2 Question And Controls\n\n"
        "Absolute governance usually froze STM. Can opening a few leading directions improve prediction, "
        "and does adapting their count help more than always opening eight? LTM remains trainable in every arm.\n\n"
        + _table(["Fresh policy", "STM chart", "cS", "FD strength"], rows)
        + "\n\nRelative G uses raw joint predictive variance: `V(0) + rho * max(0, V(108) - V(0))`. "
        "The safety factor is one. At rho=0, variance-neutral or reducing motion is allowed; this is not Frozen. "
        "K8 and Relative G resolve spectral ties the same way. R contrasts compare complete policies.\n\n"
        + _historical(historical))


def _fit_count_fractions(rows, predicate):
    return fix1._fit_mean(rows, "governor_stm_selected", lambda k: 100 * predicate(k))


def _development(records, selection, readiness):
    groups, parents = defaultdict(list), defaultdict(list)
    for row in records:
        if row.get("partition") != "development" or not fix1._complete(row):
            continue
        risk = fix1._points(row, "novel_mse")
        n = int(max(risk))
        if set(risk) != set(range(n + 1)) or row.get("replica") is None:
            continue
        if row["policy"] == "F":
            parents[row["replica"], row.get("c_s")].append((n, row))
        groups[row["policy"], row.get("rho"), row.get("c_s"), n].append(row)

    rendered = []
    for (policy, rho, c_s, n), paths in sorted(groups.items(), key=lambda item: (item[0][3], str(item[0][:3]))):
        gains, average, endpoint = [], [], []
        risk = [_mean(v for i, v in fix1._points(path, "novel_mse").items() if i > 0) for path in paths]
        for path, path_risk in zip(paths, risk):
            matching = [(h, r) for h, r in parents[path["replica"], c_s] if h >= n
                        and r.get("plan_hash") == path.get("plan_hash")]
            if not matching:
                continue
            h, parent = min(matching, key=lambda item: item[0])
            if sum(size == h for size, _ in matching) != 1:
                continue
            old, baseline = fix1._points(path, "base_mse"), fix1._points(parent, "base_mse")
            gap = [math.sqrt(old[i]) - math.sqrt(baseline[i]) for i in range(1, n + 1)]
            parent_risk = fix1._points(parent, "novel_mse")
            gains.append(_mean(parent_risk[i] for i in range(1, n + 1)) - path_risk)
            average.append(_mean(gap))
            endpoint.append(gap[-1])
        label = f"{policy} (rho={_number(rho)})" if policy == RELATIVE else policy
        rendered.append([label, n, len(paths), _number(_mean(risk)),
                         f"{_number(_mean(gains))} ({len(gains)})",
                         f"{_number(_mean(average))} / {_number(_mean(endpoint))}",
                         _number(_fit_count_fractions(paths, lambda k: 2 <= k <= 16)),
                         _number(_mean(_endpoint_value(p, "learning_seconds") for p in paths))])
    finalists = selection.get("finalists")
    if isinstance(finalists, Mapping):
        finalists = list(finalists.values())
    if isinstance(finalists, (list, tuple)):
        finalists = ", ".join(_number(x.get("rho") if isinstance(x, Mapping) else x) for x in finalists)
    matched = selection.get("retention_matched")
    status = "matched" if matched is True else "mismatch; best-bet selection" if matched is False else "pending"
    body = _table(["Policy", "Novel grids", "Paths", "Budget risk", "F gain (pairs)", "Old avg / end gap (px)",
                   "2-16 fits (%)", "Online s/path"], rendered) if rendered else "No completed development paths yet."
    return _cell("development", "## Fix 2 Development\n\n"
        f"Selected rho: {_number(selection.get('rho'))}; finalists: {_text(finalists)}; retention: {status}. "
        f"Pilot parent online-path timing (s, recorded): {_number(readiness.get('parent_seconds'))}. "
        + _text(selection.get("warning", "")) + "\n\n" + body
        + "\n\nShort screens and full paths are separate strata, never pooled or added for cost. "
        "F is truncated to the candidate's novel horizon within replica. Old gaps are policy minus F; "
        "selection checks .10 px average/end gaps and the .50 px deterioration safeguard. "
        "Path averages have equal weight. Development is not confirmation.")


def _curves_cell(records, analysis):
    fresh = fix1._fresh(records)
    complete = [r for r in fresh if fix1._complete(r)]
    primary = _comparison(analysis, *PRIMARY[0])
    curves, x = fix1._curves(primary)
    if not fresh and not curves:
        return None
    shared = [{a["replica"] for a, _ in fix1._paired(complete, "F", policy)}
              for policy in POLICIES if policy != "F"]
    blocks = set.intersection(*shared)

    def draw(figure):
        for axis, field, label in zip(figure.subplots(1, 2), ("novel_mse", "base_mse"), ("Novel", "Old")):
            if not fresh and curves:
                for role, policy in zip(("parent", "treatment"), PRIMARY[0]):
                    y = _mapping(curves.get(role), "paired curve").get(field)
                    fix1._plot_curve(axis, x, y, policy, COLORS[policy], "-")
            else:
                for policy in POLICIES:
                    group = [r for r in (complete or fresh) if r["policy"] == policy
                             and (not blocks or r.get("replica") in blocks)]
                    n, y = fix1._mean_curve(group, field)
                    fix1._plot_curve(axis, n, y, f"{policy} (paths={len(group)})", COLORS[policy], "-")
            fix1._finish(axis, f"{label} held-out curve", "Novel grids", "Squared pixels / landmark")

    cell = _figure("fresh-curves", "Fresh held-out risk (unsmoothed)", draw)
    summary = (f"Common complete five-policy blocks: {len(blocks)}." if blocks else
               "No trajectory records supplied; curves use the primary paired analysis."
               if not fresh else "No complete five-policy blocks; available paths are descriptive only.")
    cell.source += "\n\n" + summary + " Contrast-specific pair counts are below."
    return cell


def _paired_effects(analysis):
    rows = []
    for parent, policy in EFFECTS:
        comp = _comparison(analysis, parent, policy)
        n, gain = comp.get("n_pairs"), _mapping(comp.get("auc_gain"), "AUC gain")
        boot = {**gain, "mean": None}
        sensitivity = fix1._effect(boot, n, bootstrap=True).removeprefix("unavailable ")
        count = _number(n) + (" (weak)" if _finite(n) and n < 3 else "")
        rows.append([f"{parent} -> {policy}", count, fix1._effect(gain, n), sensitivity,
                     _number(gain.get("favorable_replicas", gain.get("favorable"))),
                     fix1._effect(comp.get("old_average_rms_gap"), n),
                     fix1._effect(comp.get("old_endpoint_rms_gap"), n)])
    return _cell("paired-effects", _table(
        ["Reference -> policy", "Pairs", "Novel gain [Student 95% CI]", "Bootstrap sensitivity",
         "Favorable", "Old avg gap (px)", "Old end gap (px)"], rows)
        + "\n\nPositive novel gain favors the policy; old RMS gaps are signed policy minus reference. "
        "Fewer than three pairs means weak precision: no ordinary paired intervals. "
        "This exploratory multi-contrast study does not establish equivalence.")


def _endpoint_value(row, field):
    if _finite(row.get(field)):
        return row[field]
    metrics = row["metrics"]
    return max(metrics, key=fix1._clock).get(field) if metrics else None


def _last_fit_value(row, field):
    return row.get(field) if row.get(field) is not None else row["fits"][-1].get(field) if row["fits"] else None


def _spread(fit):
    v0, full = fit.get("governor_frozen_variance"), fit.get("governor_all_open_variance")
    if _finite(v0) and _finite(full):
        return full - v0
    caps, values = fit.get("governor_caps"), fit.get("governor_cap_variances")
    if not isinstance(values, (list, tuple)) or not values:
        return None
    if not isinstance(caps, (list, tuple)) or len(caps) != len(values) or 0 not in caps or 108 not in caps:
        return None
    v0, full = values[caps.index(0)], values[caps.index(108)]
    return full - v0 if _finite(v0) and _finite(full) else None


def _groups(records):
    groups = {policy: [] for policy in POLICIES}
    for row in fix1._fresh(records):
        if fix1._complete(row):
            groups[row["policy"]].append(row)
    return groups


def _health(groups):
    if not any(r["fits"] for rows in groups.values() for r in rows):
        return []

    def draw(figure):
        figure.set_size_inches(12, 3.5)
        counts, dimension, motion = figure.subplots(1, 3)
        for i, (policy, rows) in enumerate(groups.items()):
            fractions = [_fit_count_fractions(rows, lambda k: k == count) for count in COUNTS]
            if all(_finite(v) for v in fractions):
                counts.bar(np.arange(len(COUNTS)) + (i - 2) * .15, fractions, width=.15,
                           color=COLORS[policy], label=policy)
            exposure = [v for r in rows if _finite(v := _last_fit_value(r, "stm_effective_dimension"))]
            if exposure:
                dimension.scatter([i] * len(exposure), exposure, color=COLORS[policy], alpha=.75)
            n, y = fix1._fit_series(rows, "governor_stm_motion")
            fix1._plot_curve(motion, n, y, policy, COLORS[policy], "-")
        counts.set(xticks=range(len(COUNTS)), xticklabels=COUNTS, ylim=(0, 105))
        dimension.set(xticks=range(len(POLICIES)), xticklabels=POLICIES, ylim=(-4, 112))
        dimension.tick_params(axis="x", labelrotation=22)
        fix1._finish(counts, "Selected STM counts", "Directions per fit", "Fits (%)")
        fix1._finish(dimension, "Effective dimension", "Policy (one point per replica)", "Final effective dimension")
        fix1._finish(motion, "Actual STM movement", "Fit index (not a sample budget)", "Mean displacement norm")

    figure = _figure("health-figure", "Fresh STM opportunity and motion", draw)
    rows = []
    for policy, group in groups.items():
        fit = lambda key, transform=lambda x: x: _number(fix1._fit_mean(group, key, transform))
        count = lambda pred: _number(_fit_count_fractions(group, pred))
        spread = _mean(_mean(_spread(f) for f in r["fits"]) for r in group)
        def sensitivity(path):
            return _mean(100 * (f["governor_strict_stm_selected"] != f["governor_stm_selected"])
                         for f in path["fits"] if _finite(f.get("governor_strict_stm_selected"))
                         and _finite(f.get("governor_stm_selected")))
        rows.append([policy, " / ".join(count(lambda k: k == n) for n in (0, 8, 108)),
                     count(lambda k: 2 <= k <= 16), fit("governor_tie_at_cutoff", lambda x: 100 * bool(x)),
                     _number(_mean(sensitivity(r) for r in group)), _number(spread),
                     fit("governor_nonpositive_spread", lambda x: 100 * bool(x)),
                     f"{fit('governor_variance')} / {fit('governor_ceiling')}",
                     f"{fit('governor_basis_seconds')} / {fit('governor_forecast_seconds')}"])
    table = _cell("health-summary", _table(["Fresh policy", "0 / 8 / 108 (%)", "2-16 (%)", "Cutoff ties (%)",
                   "Changed vs strict (%)", "Raw V(108)-V(0)", "Nonpositive (%)", "Raw V(k) / ceiling", "Basis / forecast s/fit"], rows)
        + "\n\nFit summaries weight paths equally over recorded values; missing is not zero. Effective dimension "
        "measures cumulative opportunity to move, not parameter count or realized learning. "
        "Cutoff ties are spectral; changed vs strict reports the effect of variance comparison roundoff tolerance. "
        "Raw forecast variance is joint LTM/STM noise, not a bound on error.")
    return [figure, table]


def _diagnostics(groups, audits):
    rows = []
    for policy, paths in groups.items():
        for row in paths:
            exposure = _last_fit_value(row, "stm_output_exposure")
            exposure = ", ".join(map(_number, exposure)) if isinstance(exposure, (list, tuple)) and len(exposure) == 9 else None
            retired = _rows(row.get("retired_audit"), "retired audit")
            mse = _mean(r.get("squared_error") for r in retired)
            rows.append([policy, row.get("replica"), _last_fit_value(row, "first_stm_b_update"),
                         _number(fix1._fit_mean([row], "governor_factor_a_motion")),
                         _number(fix1._fit_mean([row], "governor_factor_b_motion")),
                         exposure, _number(math.sqrt(mse) if mse is not None and mse >= 0 else None),
                         _number(row.get("solver_failures")),
                         _number(fix1._fit_mean([row], "gradient_inf_norm"))])
    output = _table(["Policy", "Replica", "First B update", "A motion", "B motion", "B exposure by cell",
                     "Retired RMS (px)", "Solver failures", "Mean gradient inf-norm"], rows) if rows else "No complete fresh diagnostics."
    return _cell("diagnostics", fix1._details("Fidelity audits, output exposure, retirement and solver health",
        output + "\n\n### Forecast vs nonlinear-fit audits\n\n" + _audit_table(audits)))


def _audit_table(audits):
    rows, notes = [], []
    for audit in _rows(audits, "audits"):
        n, selected = _number(audit.get("n")), audit.get("selected_k")
        rho, draws = _number(audit.get("rho")), _number(audit.get("draws"))
        for fit in _rows(audit.get("fits"), "audit fits"):
            k = fit.get("k")
            actual_delta = _number(fit.get("actual_delta"))
            interval = fit.get("paired_delta_interval")
            if isinstance(interval, (list, tuple)) and len(interval) == 2 and all(map(_finite, interval)):
                actual_delta += " [" + ", ".join(map(_number, interval)) + "]"
            rows.append([n, rho, _number(k) + (" (selected)" if _finite(k) and k == selected else ""), draws,
                         _number(fit.get("forecast_variance")), _number(fit.get("actual_variance")),
                         _number(fit.get("linearized_fit_variance")), _number(fit.get("forecast_delta")), actual_delta])
        notes.append(f"n={n}: {_number(audit.get('seconds'))} audit s. " + _text(audit.get("qualification", "")))
    if not rows:
        return "No committed fidelity comparisons supplied." + ("\n\n" + " ".join(notes) if notes else "")
    return (_table(["Novel grids", "rho", "k", "Draws", "Forecast V", "Nonlinear V", "Linearized fit V",
                    "Forecast delta", "Nonlinear delta [paired interval]"], rows)
            + "\n\nDeltas are versus k=0 on the same target draws. Audit seconds are not online learning time. "
            + " ".join(notes))


def _sample_curves(analysis):
    available = [(p, t) for p, t in INVERSES if _comparison(analysis, p, t).get("paired_curves")]
    if not available:
        return None

    def draw(figure):
        height = math.ceil(len(available) / 2)
        figure.set_size_inches(10, height * 2.7)
        axes = figure.subplots(height, 2, squeeze=False).ravel()
        for axis, (parent, policy) in zip(axes, available):
            curves, x = fix1._curves(_comparison(analysis, parent, policy))
            for role, name in (("parent", parent), ("treatment", policy)):
                y = _mapping(curves.get(role), "paired curve").get("novel_mse")
                fix1._plot_curve(axis, x, y, name, COLORS[name], "-")
            _, point, _, _, _ = fix1._inverse(analysis, parent, policy)
            target = point.get("target_mse")
            if _finite(target):
                axis.axhline(target, color="#525252", linestyle=":", label="Reference endpoint")
                own, match, _ = fix1._crossing_budgets(analysis, parent, policy, point)
                for n, name in ((own, parent), (match if point.get("status") == "valid" else None, policy)):
                    if _finite(n) and x and min(x) <= n <= max(x):
                        axis.scatter(n, target, marker="x", color=COLORS[name], zorder=4)
            fix1._finish(axis, f"{parent} -> {policy}", "Novel grids", "Novel risk (px squared)")
        for axis in axes[len(available):]:
            axis.set_visible(False)

    return _figure("sample-curves", "Sample equivalence: paired unsmoothed risks and crossings", draw)


def _sample_equivalence(analysis):
    table, notes = fix1._efficiency_table(analysis, INVERSES)
    details = []
    for (parent, policy), note in zip(INVERSES, notes):
        _, point, boot, count, supported = fix1._inverse(analysis, parent, policy)
        ci = _mapping(boot.get("ci"), "inverse intervals") if supported else {}
        matched = fix1._effect({"mean": point.get("matched_old_rms_gap"), "ci": ci.get("matched_old_rms_gap")},
                               count if supported else None)
        crossings = point.get("downward_crossings")
        n_crossings = len(crossings) if isinstance(crossings, (list, tuple)) else None
        details.append(f"{note} Point downward crossings: {_number(n_crossings)}; "
                       f"matched old gap [inverse 95% CI]: {matched} px; "
                       f"matched online seconds (reference / policy): {_number(point.get('parent_learning_seconds'))} / "
                       f"{_number(point.get('treatment_learning_seconds'))}.")
    return _cell("sample-equivalence", "## Fix 2 Sample Equivalence\n\n" + table
        + "\n\nMatch the reference's mean endpoint risk at its budget (100 novel grids in production). "
        "Use the last downward crossing sustained to the observed endpoint, interpolated in range; no extrapolation. "
        "The reference's own crossing can be earlier than its endpoint. Initially met targets are not wins. "
        "The 5% meaningful-target check and .10 px retention tolerances qualify, but do not prove, savings.\n\n"
        "`f = 1 - n_policy/100`, `q = T_policy(n_policy)/T_reference(100)`, `S = f/q` at the production horizon. "
        "Reduced horizons use their recorded reference budget and do not qualify a 100-grid saving. "
        "Timing includes online selection, forecasts, fitting, replay and archive maintenance, excluding separate audits, "
        "initialization, evaluation and reporting. Total arrivals are separate from novel grids; replay and probes are not samples. "
        "The final protocol uses 2,000 whole-paired-replica bootstrap draws with target and crossing recomputed per draw. "
        "Any unsupported draw withholds ordinary inverse intervals, even with a point match.\n\n"
        + fix1._details("Crossing support, compute and retention checks", "\n\n".join(details)))


def _conclusion(analysis):
    lines = []
    for parent, topic in (("Frozen", "Allowing STM to move"), ("K8", "Adapting the count"), ("F", "Primary contrast")):
        comp = _comparison(analysis, parent, RELATIVE)
        gain = _mapping(comp.get("auc_gain"), "AUC gain")
        n = comp.get("n_pairs")
        if not _finite(gain.get("mean")) or not _finite(n) or n < 1:
            lines.append(f"**{topic}:** no complete Relative G / {parent} result yet.")
            continue
        value, point, _, _, supported = fix1._inverse(analysis, parent, RELATIVE)
        verdict = (f"**{topic}:** Relative G vs {parent} gain {fix1._effect(gain, n)} ({_number(n)} pairs); "
                   f"equal-budget online cost ratio {_number(value.get('equal_budget_online_time_ratio'))}.")
        ci = gain.get("ci")
        if n >= 3 and isinstance(ci, (list, tuple)) and len(ci) == 2 and all(map(_finite, ci)):
            if ci[0] > 0:
                verdict += " The nominal interval favors Relative G; whether the benefit earns the cost is separate."
            elif ci[1] < 0:
                verdict += f" The nominal interval favors {parent}."
            else:
                verdict += " The interval includes zero; the effect is unresolved."
        else:
            verdict += " No ordinary paired interval is available."
        if fix1._qualified(value, point, supported):
            own, match, delta = fix1._crossing_budgets(analysis, parent, RELATIVE, point)
            verdict += (f" Working retention checks pass: {_number(match)} vs {_number(own)} novel grids "
                        f"at the same target (incremental difference: {_number(delta)} grids, exploratory).")
        else:
            verdict += " No qualified sample saving established."
        if parent == "Frozen":
            k8 = _comparison(analysis, "Frozen", "K8")
            if _finite(_mapping(k8.get("auc_gain"), "K8 AUC gain").get("mean")):
                verdict += f" K8 vs Frozen gain: {fix1._effect(k8['auc_gain'], k8.get('n_pairs'))}."
        if parent == "K8":
            verdict += " The contrast can change typical capacity as well as timing; it is not an equivalence test."
        lines.append(verdict)
    return _cell("conclusion", "## Fix 2 Conclusion\n\n" + "\n\n".join(lines))


def build_cells(snapshot, *, root=None):
    """Render Fix 2 cells; no filesystem reads or inference."""
    snapshot = _mapping(snapshot, "snapshot")
    analysis = _mapping(snapshot.get("analysis"), "analysis")
    if snapshot.get("protocol") and analysis.get("protocol") and snapshot["protocol"] != analysis["protocol"]:
        raise ValueError("snapshot and analysis protocols disagree")
    records = [r for r in fix1._records(snapshot.get("records")) if r.get("policy") in POLICIES]
    root = root if root is not None else snapshot.get("artifact_root")
    progress = _mapping(snapshot.get("progress"), "progress")
    selection = _mapping(snapshot.get("selection", analysis.get("selection")), "selection")
    cells = [_progress(progress, root), _settings(snapshot.get("settings"), _mapping(snapshot.get("historical"), "historical"))]
    changes = _rows(snapshot.get("changes"), "changes")
    if changes:
        cells.append(_cell("changes", "### Recorded Changes\n\n" + "\n\n".join(_text(c.get("description")) for c in changes)))
    cells.append(_development(records, selection, _mapping(snapshot.get("readiness"), "readiness")))
    fresh = _curves_cell(records, analysis)
    cells.append(_cell("fresh", "## Fix 2 Fresh Evidence\n\n" + (
        "Partial assessment; only available evidence is shown." if fresh is not None and analysis.get("partial") is True else
        "Only committed fresh paths enter paired contrasts." if fresh is not None else "No fresh curves supplied yet.")))
    if fresh is not None:
        cells.append(fresh)
    groups = _groups(records)
    cells.extend([_paired_effects(analysis), *_health(groups), _diagnostics(groups, snapshot.get("audits"))])
    samples = _sample_curves(analysis)
    if samples is not None:
        cells.append(samples)
    cells.extend([_sample_equivalence(analysis), _conclusion(analysis)])
    return cells


def publish(snapshot, notebook, store=None):
    """Atomically replace only Fix 2 cells: progress first, evidence after history."""
    root = getattr(store, "root", None) or snapshot.get("artifact_root")
    cells = build_cells(snapshot, root=root)
    path = Path(notebook)
    if root is not None:
        artifact_path = Path(root)
        if not artifact_path.is_absolute():
            artifact_path = Path(__file__).resolve().parents[2] / artifact_path
        link = quote(os.path.relpath(artifact_path, path.parent), safe="/.")
        cells.insert(-1, _cell("artifacts", f"[Fix 2 committed artifacts and scalar diagnostics]({link}/)."))
    book = nbformat.read(path, as_version=4) if path.exists() else nbformat.v4.new_notebook()
    book.cells = cells[:1] + [c for c in book.cells if not owned(c)] + cells[1:]
    nbformat.validate(book)
    data = nbformat.writes(book).encode("utf-8")
    reserve = getattr(store, "reserve", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with reserve(len(data)) if reserve else nullcontext():
        fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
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
            Path(name).unlink(missing_ok=True)
    return {"notebook": str(path), "protocol": snapshot.get("protocol", PROTOCOL)}
