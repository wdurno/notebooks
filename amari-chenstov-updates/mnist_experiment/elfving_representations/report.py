"""Publish a concise, static Plan 21 notebook from sealed scalar artifacts."""

from __future__ import annotations

import base64
from collections.abc import Mapping
import io
import math
import os
from pathlib import Path
import tempfile

import nbformat
import numpy as np

from mnist_experiment.variance_governor.report import _details, _effect, _table, _text

from . import PROTOCOL
from .analysis import ARMS, PRIMARY, analyze


LABELS = dict(zip(ARMS, ("Supervised incumbent", "Decorrelation", "D-optimal",
                         "Paired consistency", "Elfving invariance", "Elfving decision precision",
                         "Gap reconstruction")))
COLORS = dict(zip(ARMS, ("#333333", "#35728a", "#956114", "#825386", "#14745c", "#a63751", "#305bb0")))
STYLES = dict(zip(ARMS, ("-", "--", "-.", ":", "-", "--", "-.")))
MSE = "Squared pixels per landmark"


def _num(value):
    return f"{value:.4g}" if type(value) in (int, float) and math.isfinite(value) else "n/a"


def _cell(name, source):
    return nbformat.v4.new_markdown_cell(source, id=f"plan21-{name}")


def _png(name, title, data):
    cell = _cell(name, f"{title}\n\n![{title}](attachment:{name}.png)")
    cell.attachments = {f"{name}.png": {"image/png": base64.b64encode(data).decode("ascii")}}
    return cell


def _figure(name, title, draw, *, size=(9, 3.2)):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    draw(fig)
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=125)
    fig.clear()
    return _png(name, title, stream.getvalue())


def _progress(status, result):
    def first(*keys, default="not recorded"):
        return next((status[k] for k in keys if status.get(k) is not None), default)

    planned = first("planned_units", "units_planned")
    done = first("completed_units", "completed_paths", "units_completed",
                 default=result["n_records"] + sum(d["n_records"] for d in result["development"].values()))
    blocks = len(result["complete_blocks"])
    charged = first("charged_hours", "active_hours", default=None)
    if charged is None and type(status.get("active_seconds")) in (int, float):
        charged = status["active_seconds"] / 3600
    warnings = status.get("warnings") or []
    if isinstance(warnings, str):
        warnings = [warnings]
    if isinstance(status.get("repairs"), (tuple, list)):
        warnings = [*warnings, *status["repairs"]]
    if result["partial"] or blocks < len(result["replicas"]):
        warnings = ["Partial evidence; pair counts can differ by contrast.", *warnings]
    return _cell("status", "# Plan 21: Elfving-Inspired Representations\n\n" + "\n".join((
        f"**Phase:** {_text(first('phase', 'stage'))} ({_text(first('status', default='snapshot'))})  ",
        f"**Completed units:** {_text(done)} / {_text(planned)}; **fresh A-G blocks:** {blocks} / "
        f"{_text(first('planned_fresh_blocks', 'planned_blocks', 'fresh_blocks', 'confirmation_replicas'))} "
        f"({result['n_records']} fresh paths across {len(result['replicas'])} observed blocks)  ",
        f"**Charged hours:** {_num(charged)}; **remaining forecast (hours):** "
        f"{_num(first('forecast_hours', 'remaining_forecast_hours', 'forecast_remaining_hours'))}; "
        f"**hours left under cap:** {_num(first('remaining_hours'))}  ",
        f"**Current unit:** {_text(first('current'))}; **novel grids:** {_text(first('novel_count'))}  ",
        f"**Heartbeat:** {_text(first('heartbeat', 'updated_at'))}  ",
        f"**Run root:** {_text(first('run_root', 'artifact_root', 'root'))}",
    )) + ("\n\n" + "\n".join(f"- {_text(w)}" for w in warnings) if warnings else ""))


def _conditions():
    descriptions = (
        "No extra loss. Train on landmark prediction alone.",
        "Penalize correlations between different encoder features.",
        "Encourage coverage across feature directions by maximizing the log determinant of the "
        "scale-normalized feature covariance with damping.",
        "Make features similar when the handwriting changes but the true motion stays the same.",
        "Use the same pairs as D, but weight feature differences more heavily along directions "
        "with less information in the support batch.",
        "For pairs with the same handwriting but different motion, teach an auxiliary linear fit "
        "to recover the true nonzero motion gap and penalize observation weights that do not "
        "contribute to reconstructing it.",
        "Use the same pairs and auxiliary fit as F, but penalize only the gap reconstruction error.",
    )
    return _cell("conditions", "## Experimental Conditions\n\n"
        "The letters below identify the conditions in every plot. Each condition uses the same "
        "landmark prediction loss. The only treatment is the **extra encoder loss during "
        "initialization**, which is switched off before continual learning.\n\n"
        + _table(["ID", "Condition", "What changes during initialization"], [
            (f"**{arm}**", LABELS[arm], description)
            for arm, description in zip(ARMS, descriptions, strict=True)
        ]) + "\n\n"
        "**Held fixed online:** All seven use the same incoming grids, replay policy, "
        "rank-64-plus-diagonal EWC on LTM, and unrestricted rank-one STM with the finite-difference "
        "(FD) penalty. A is the no-extra-loss control, not a no-FD control. Each arm starts "
        "online learning from its own fitted weights and Fisher estimate.\n\n"
        "**Key comparisons:** E vs D tests information weighting for invariance. F vs G tests the "
        "extra observation-weight penalty beyond gap reconstruction. E vs A and F vs A test whether "
        "either proposed method improves on ordinary initialization.")


def _intro():
    return _cell("design", "## Two Questions\n\n"
        "Can initialization suppress handwriting differences at fixed motion? Separately, can it preserve "
        "nonzero motion gaps while reducing unnecessary observation-weight energy? All arms use the same "
        "online learner. These are known MNIST landmark displacements, not robotic action returns under a "
        "common continuation policy; robotic decision precision remains untested.\n\n"
        + _table(["Geometry / handwriting", "Handwriting i", "Handwriting j", "Across row"], [
            ("Motion i", "$x_{ii}$ original", "$x_{ij}$ crossed", "True gap = 0"),
            ("Motion j", "$x_{ji}$ crossed", "$x_{jj}$ original", "True gap = 0"),
            ("Down column (top minus bottom)", "$y_i-y_j$", "$y_i-y_j$", "Same oriented gap"),
        ]))


def _pilot(pilot):
    rows = [(label, _num(pilot.get(key))) for key, label in (
        ("epsilon", "Damping"), ("cadence", "Auxiliary step cadence"),
        ("baseline_init_seconds", "Baseline initialization (s)"), ("aux_init_seconds", "Auxiliary initialization (s)"),
        ("path_seconds", "Full online path (s)"), ("prefix_fraction", "Online cost fraction at prefix"),
        ("forecast_hours", "Active-hour forecast"),
    ) if pilot.get(key) is not None]
    numerical = pilot.get("numerical")
    numerical = _scalar_lines(numerical)
    details = []
    for key in ("strength_grid", "gradient_ratios"):
        values = pilot.get(key, {})
        if isinstance(values, Mapping):
            details.extend(f"- {_text(key)} / {_text(arm)}: {_display(value)}" for arm, value in values.items())
    return _cell("pilot", "## Pilot\n\n" + (_table(["Measurement", "Value"], rows) if rows else
        "No sealed timing measurements yet.") + ("\n\n" + _details("Pilot numerical and gradient checks",
        "\n".join(numerical + details)) if numerical or details else ""))


def _display(value):
    if isinstance(value, (tuple, list)) and len(value) <= 12:
        return ", ".join(_num(v) if type(v) in (int, float) else _text(v) for v in value
                         if v is None or isinstance(v, (str, int, float)))
    if isinstance(value, (str, bool)):
        return _text(value)
    return _num(value)


def _scalar_lines(values):
    if not isinstance(values, Mapping):
        return []
    return [f"- {_text(k)}: {_display(v)}" for k, v in values.items()
            if v is None or isinstance(v, (str, bool, int, float))]


def _development(result, payload):
    selected = payload.get("selected", {})
    source = [*payload.get("candidates", []), *payload.get("full", [])]
    if not source:
        for horizon, ctx in result["development"].items():
            for name, c in ctx["contrasts"].items():
                if not name.startswith("A->") or not c["n_pairs"]:
                    continue
                risk = float(np.mean(c["paired_curves"]["treatment"]["novel_mse"][1:]))
                source.append(dict(arm=c["treatment"], strength=c["treatment_strength"], risk=risk,
                                   horizon=int(horizon), violation=c["retention_screen"]["max_excess"],
                                   pairs=c["n_pairs"]))
    body = "## Development Only\n\n"
    if selected:
        body += "**Sealed strengths:** " + "; ".join(f"{a}: {_num(selected[a])}" for a in ARMS if a in selected) + ".\n\n"
    else:
        body += "No sealed selection supplied.\n\n"
    if not source:
        return [_cell("development", body + "No paired screening outcomes yet.")]
    body += "Crosses mark retention mismatches; open circles mark sealed selections, not fresh tuning. Horizons are separate."
    rows = []
    for r in source:
        if r.get("arm") not in ARMS:
            raise ValueError("unknown development candidate arm")
        rows.append([r["arm"], *[_display(r.get(k)) for k in ("horizon", "strength", "pairs", "risk", "retention_gap",
                    "absolute_old_gap", "violation", "init_seconds")]])
    for horizon, ctx in result["development"].items():
        fg = [(c["treatment_strength"], c["n_pairs"], c["auc_gain"]["mean"])
              for c in ctx["contrasts"].values() if c["parent"] == "G" and c["n_pairs"]]
        if fg:
            body += f"\n\n**Equal-strength F/G at {horizon} grids:** " + "; ".join(
                f"{_num(s)}: {_num(g)} novel risk gain ({n} pairs)" for s, n, g in fg) + "."
    body += "\n\n" + _details("Screening and continuation rows", _table(
        ["Arm", "Horizon", "Strength", "Pairs", "Risk", "Retention gap", "Absolute old gap", "Excess", "Init s"], rows))

    def draw(fig):
        horizons = sorted({r.get("horizon", payload.get("horizon")) for r in source}, key=lambda h: (h is None, h or 0))
        for ax, horizon in zip(fig.subplots(1, len(horizons), squeeze=False, sharey=True)[0], horizons):
            for i, arm in enumerate(ARMS):
                candidates = sorted((r for r in source if r["arm"] == arm and
                                     r.get("horizon", payload.get("horizon")) == horizon),
                                    key=lambda r: r.get("strength") or 0)
                for j, row in enumerate(candidates):
                    if _num(row.get("risk")) == "n/a":
                        continue
                    x = i + .17 * (j - (len(candidates) - 1) / 2)
                    y = row["risk"]
                    ax.plot(x, y, "x" if (row.get("violation") or 0) > 0 else "o", color=COLORS[arm], ms=5)
                    if arm in selected and row.get("strength") == selected[arm]:
                        ax.plot(x, y, "o", mfc="none", mec=COLORS[arm], ms=11)
            ax.set(xticks=range(len(ARMS)), xticklabels=ARMS, title=f"{horizon} novel grids" if horizon else "Horizon unavailable")
            ax.grid(axis="y", alpha=.2)
        fig.axes[0].set_ylabel(MSE)

    return [_cell("development", body), _figure("screening", "Paired novel budget risk by candidate", draw)]


def _audits(records, result):
    fresh = [r for r in records if r["partition"] == "confirmation"]
    if not fresh and result["development"]:
        n = max(map(int, result["development"]))
        fresh = [r for r in records if r["partition"] == "development" and len(r["metrics"]) - 1 == n]
    # Don't average different development strengths together.
    rows = {}
    for record in fresh:
        arm, strength = record["arm"], record.get("strength")
        diag = (record.get("diagnostics") or {}).get("representation", {}) or {}
        for when in ("initial", "endpoint"):
            for panel in ("nominal", "blurred"):
                audit = (diag.get(when) or {}).get(panel)
                if isinstance(audit, Mapping) and audit:
                    key = arm, strength if record["partition"] == "development" else None, when, panel
                    rows.setdefault(key, []).append(audit)
    body = "## Representation Audits\n\n"
    if not rows:
        return [_cell("audits", body + "No committed representation audits yet.")]

    def mean(group, key):
        values = [a.get(key) for a in group]
        return float(np.mean(values)) if all(_num(v) != "n/a" for v in values) else None

    labels = {key[:2]: key[0] if key[1] is None else f"{key[0]}@{_num(key[1])}" for key in rows}
    body += ("Same-motion disagreement and nonzero-gap error are squared pixels per landmark. "
             "Gap gain diagnoses sensitivity, not downstream savings. F's two terms are target-whitened "
             "gap reconstruction and orthogonal weight energy; missing terms are not zero. "
             "Refits are read-only frozen-encoder probes.")
    table = []
    for key, group in sorted(rows.items(), key=lambda item: str(item[0])):
        fields = [_num(mean(group, field)) for field in ("invariance_mse", "gap_mse", "gap_gain", "effective_rank",
                                                          "gap_reconstruction", "orthogonal_energy")]
        prefixes = sorted({v["grids"] for a in group for v in a.get("refit", [])})
        refits = ", ".join(f"{n}: {_num(mean([next((v for v in a.get('refit', []) if v['grids'] == n), {}) for a in group], 'mse'))}"
                           for n in prefixes)
        table.append([labels[key[:2]], key[2], key[3], len(group), *fields, refits or "n/a"])
    body += "\n\n" + _details("Audit values by checkpoint and panel", _table(
        ["Arm", "Checkpoint", "Panel", "Paths", "Same motion", "Gap MSE", "Gap gain", "Eff. rank", "Reconstruction",
         "Orthogonal", "Refit grids: MSE"], table))

    def draw(fig):
        arms = sorted(labels, key=str)
        axes = fig.subplots(1, 3)
        for ax, field, title in zip(axes[:2], ("invariance_mse", "gap_mse"),
                                   ("Same-motion disagreement", "Nonzero-gap prediction error")):
            for i, key in enumerate(arms):
                for j, (when, panel) in enumerate((("initial", "nominal"), ("endpoint", "nominal"),
                                                   ("initial", "blurred"), ("endpoint", "blurred"))):
                    group = rows.get((*key, when, panel))
                    value = mean(group, field) if group else None
                    if value is not None:
                        ax.plot(i + .14 * (j - 1.5), value, "o" if panel == "nominal" else "s",
                                mfc=COLORS[key[0]] if when == "endpoint" else "none", mec=COLORS[key[0]], ms=5)
            ax.set(title=title, ylabel=MSE)
        for i, key in enumerate(arms):
            for offset, when in ((-.16, "initial"), (.16, "endpoint")):
                group = rows.get((*key, when, "nominal"))
                if not group:
                    continue
                reconstruction, energy = mean(group, "gap_reconstruction"), mean(group, "orthogonal_energy")
                if reconstruction is not None and energy is not None:
                    axes[2].bar(i + offset, reconstruction, .27, color="#367c90", alpha=.6 if offset < 0 else 1)
                    axes[2].bar(i + offset, energy, .27, bottom=reconstruction, color="#c78a40", alpha=.6 if offset < 0 else 1)
        axes[2].set(title="F decomposition (nominal)", ylabel="Weight energy")
        for ax in axes:
            ax.set(xticks=range(len(arms)), xticklabels=[labels[k] for k in arms])
            if any(len(labels[k]) > 1 for k in arms):
                ax.tick_params(axis="x", labelrotation=45, labelsize=7)
            ax.grid(axis="y", alpha=.2)

    return [_cell("audits", body), _figure("representation", "Circles: nominal; squares: blurred; open: initial; "
            "filled: endpoint. F terms: reconstruction (blue) and orthogonal (gold), initial left, endpoint right.", draw)]


def _risk_plot(records, result):
    blocks = result["complete_blocks"]
    fresh = [r for r in records if r["partition"] == "confirmation"]
    if not fresh:
        return None

    def draw(fig):
        axes = fig.subplots(1, 2, sharex=True, sharey=True)
        for arm in ARMS:
            rows = [r for r in fresh if r["arm"] == arm and (not blocks or r["replica"] in blocks)]
            if rows:
                for ax, field in zip(axes, ("novel_mse", "base_mse")):
                    risk = np.mean([[m[field] for m in r["metrics"]] for r in rows], axis=0)
                    ax.plot(np.arange(len(risk)), risk, STYLES[arm], color=COLORS[arm], label=f"{arm} ({len(rows)})")
        for ax, title in zip(axes, ("Novel / blurred", "Old / nominal")):
            ax.set(title=title, xlabel="Novel training grids", xlim=(0, result["N"]))
            ax.grid(alpha=.2)
        axes[0].set_ylabel(MSE)
        axes[1].legend(title="Arm (paths)", fontsize=8, ncol=2)

    title = (f"Fresh mean risks on {len(blocks)} complete paired A-G blocks." if blocks else
             "Partial fresh arm means (unpaired display); the tables below use complete contrast pairs.")
    return _figure("risk", title, draw)


def _contrast_order(result):
    keys = [f"{p}->{a}" for p, a in PRIMARY]
    return [*keys, *(k for k in result["contrasts"] if k not in keys)]


def _label(comparison):
    return f"{comparison['treatment']}/{comparison['parent']}"


def _effects(result):
    body = "## Fresh Prediction And Retention\n\n" + result["warnings"][0]
    if not result["n_records"]:
        return _cell("effects", body + " No sealed fresh trajectories yet.")
    body += ("\n\nNovel gains are reference minus treatment (positive favors treatment), in squared pixels per "
             "landmark. Gain = initial transfer + difference in improvement from each start; the latter "
             "does not establish faster learning when headroom differs. Brackets are nominal paired "
             "Student 95% intervals; fewer than three pairs have no interval.")
    novel, old, sensitivity = [], [], []
    for key in _contrast_order(result):
        c = result["contrasts"][key]
        n = c["n_pairs"]
        name = _label(c)
        if not n:
            novel.append((name, 0, "n/a", "n/a", "n/a", "n/a"))
            continue
        gain = c["auc_gain"]
        novel.append((name, n, f"{gain['favorable_replicas']}/{n}", _effect(gain),
                      _effect(c["initial_transfer"]), _effect(c["improvement_difference"])))
        old.append((name, n, _effect(c["old_average_rms_gap"]), _effect(c["old_endpoint_rms_gap"]),
                    *[_num(c[f"old_{when}_absolute_rms_gap"]["mean"]) for when in ("initial", "average", "endpoint")],
                    "Flag" if c["absolute_old_gap_warning"] else ""))
        sensitivity.append((name, _display(gain["bootstrap_ci"]), _effect(c["endpoint_novel_gain"])))
    body += "\n\n" + _table(["Treatment/ref.", "Pairs", "Favorable", "Novel budget gain", "Initial transfer", "From-own-start difference"], novel)
    if old:
        body += "\n\nOld-panel gaps are treatment minus reference in pixels. Deterioration uses each arm's own start. " \
                "Working tolerances are not equivalence tests.\n\n" + _table(
            ["Contrast", "Pairs", "Avg det.", "End det.", "Abs. start", "Abs. avg", "Abs. end", "> .10 px"], old)
    if sensitivity:
        body += "\n\n" + _details("Bootstrap sensitivity and endpoints", _table(
            ["Contrast", "Novel gain bootstrap 95%", "Novel endpoint gain"], sensitivity) + "\n\n" + _table(
            ["Arm", "Paths", "Novel start MSE", "Novel end MSE", "Novel end RMS", "Old end RMS", "Novel / old within 1 px"],
            [(arm, s["n_replicas"], *[_num(s[k]) for k in ("frozen_novel_mse", "endpoint_novel_mse", "endpoint_novel_rms",
                    "endpoint_old_rms")], f"{_num(s.get('novel_accuracy1'))} / {_num(s.get('base_accuracy1'))}")
             for arm, s in result["summaries"].items()]))
    return _cell("effects", body)


def _inverses(result):
    body = "## Sample Equivalence And Compute\n\n"
    if not any(result["efficiency"].values()):
        return [_cell("efficiency", body + "No fresh pair with a common observed horizon yet.")]
    body += ("The target is the reference's final novel risk. Crossings invert unsmoothed mean curves, not "
             "individual hitting times. **f** is the fraction of the reference's full novel-grid budget saved; "
             "**q** is relative online compute to the target; **S = f/q** discounts savings by compute. "
             "Deployment includes one-time initialization and archive preparation. Online time includes "
             "preparation, fitting, replay, retirement and compression; neither ratio is total research cost.")
    names = {"valid": "Point match", "target_already_met_at_initialization": "Already met at start (transfer)",
             "target_not_reached_at_observed_endpoint": "Target not reached",
             "crossing_below_first_post_observation_checkpoint": "Below first observation",
             "invalid_online_time_denominator": "Invalid online clock"}
    main, other, costs = [], [], []
    for key in _contrast_order(result):
        if key not in result["efficiency"]:
            continue
        e = result["efficiency"][key]
        label = _label(result["contrasts"][key])
        table = main if key in {f"{p}->{a}" for p, a in PRIMARY} else other
        if e is None:
            table.append((label, 0, *(["n/a"] * 7), "No pairs"))
            continue
        p, boot = e["point"], e["bootstrap"]
        own = p["reference_self_crossing"]
        lookup = names[p["status"]]
        if e["qualified_saving"]:
            lookup = "Qualified vs full budget"
        elif p["status"] == "valid":
            lookup += "; " + "; ".join(e["qualification_reasons"])
        if p["multiple_crossings"] or own["multiple_crossings"] or boot["multiple_crossing_draws"]:
            lookup += "; multiple crossings"
        if e["incremental_saving_positive"] is False:
            lookup += "; no incremental saving"
        budget = _num(p["matching_budget"])
        if boot["ci"]:
            budget += " [" + _display(boot["ci"]["matching_budget"]) + "]"
        else:
            lookup += "; inverse CI withheld"
        table.append((label, e["n_pairs"], budget, _num(own["matching_budget"]), _num(p["incremental_grids_saved"]),
                      f"{_num(p['treatment_observations'])} / {_num(p['parent_observations'])}",
                      _num(p["f"]), _num(p["q"]), _num(p["S"]), lookup))
        costs.append((label, f"{boot['invalid']}/{boot['draws']}", names[own["status"]],
                      f"{_num(p['treatment_init_seconds'])} / {_num(p['parent_init_seconds'])}",
                      _num(e["equal_budget_online_time_ratio"]), _num(p["deployment_time_ratio"]),
                      _num(p.get("matched_old_rms_gap")), _num(p.get("matched_treatment_old_deterioration"))))
    header = ["Contrast", "Pairs", "Treat. grids (95% CI)", "Ref. own grids", "Incremental grids", "Arrivals treat./ref. full",
              "f", "q", "S", "Interpretation"]
    body += "\n\n" + _table(header, main) + "\n\n**Secondary comparisons against A**\n\n" + _table(header, other)
    body += "\n\n" + _details("Inverse support, matched retention and costs", _table(
        ["Contrast", "Unsupported draws", "Ref. crossing", "Init s treat./ref.", "Equal-budget online ratio",
         "Single-deployment ratio", "Matched old RMS gap", "Matched treat. own deterioration"], costs))

    def draw(fig):
        for ax, (parent, arm) in zip(fig.subplots(2, 2, sharex=True, sharey=True).flat, PRIMARY):
            c = result["contrasts"][f"{parent}->{arm}"]
            ax.set_title(f"{arm}/{parent} ({c['n_pairs']} pairs)")
            if not c["n_pairs"]:
                continue
            n, p = c["paired_curves"]["n"], c["efficiency"]["point"]
            for role, policy in (("parent", parent), ("treatment", arm)):
                ax.plot(n, c["paired_curves"][role]["novel_mse"], STYLES[policy], color=COLORS[policy], label=policy)
            ax.axhline(p["target_mse"], color="#777777", ls=":", lw=1, label=f"{parent} final loss")
            for point, policy in ((p, arm), (p["reference_self_crossing"], parent)):
                if point["matching_budget"] is not None:
                    ax.scatter(point["matching_budget"], p["target_mse"], color=COLORS[policy], s=21, zorder=3)
            ax.set_xlim(0, n[-1])
            ax.legend(fontsize=8)
        fig.supxlabel("Novel training grids")
        fig.supylabel(MSE)

    return [_cell("efficiency", body), _figure("inverses",
            "Dotted lines mark the reference arm's final held-out novel loss. "
            "Colored dots mark where a curve reaches that target and stays at or below it.", draw, size=(9, 5.3))]


def _conclusion(result):
    body = "## Interpretation\n\n"
    lines = []
    for parent, arm in PRIMARY:
        c = result["contrasts"][f"{parent}->{arm}"]
        if not c["n_pairs"]:
            continue
        gain = c["auc_gain"]["mean"]
        direction = "lower" if gain > 0 else "higher" if gain < 0 else "unchanged"
        e = c["efficiency"]
        p = e["point"]
        lines.append(f"- **{arm}/{parent}:** {direction} mean novel budget risk (gain {_num(gain)}; "
                     f"initial transfer {_num(c['initial_transfer']['mean'])}, from-own-start difference "
                     f"{_num(c['improvement_difference']['mean'])}). Initialization: {_num(p['treatment_init_seconds'])} vs "
                     f"{_num(p['parent_init_seconds'])} s; equal-budget online ratio {_num(e['equal_budget_online_time_ratio'])}. "
                     + ("Full-budget saving passes working checks." if e["qualified_saving"] else "No qualified saving."))
    fg = result["contrasts"]["G->F"]
    if fg["n_pairs"] and fg["parent_strength"] != fg["treatment_strength"]:
        lines.append("- F/G uses different sealed strengths: a calibrated-policy comparison, not a fixed-strength ablation.")
    return _cell("conclusion", body + ("\n".join(lines) if lines else "No paired fresh outcome to interpret yet.") +
        "\n\nA better start is transfer, not proof of faster adaptation. These are MNIST landmark-motion estimates; "
        "comparing robotic action returns under a common continuation policy remains outstanding.")


def render(path, status, records, *, development=None, pilot=None):
    """Atomically replace a static notebook. The caller supplies verified records.

    ``status`` is a progress mapping (``partial`` defaults to True). An optional
    ``example_png`` in pilot or status is a committed four-corner PNG path or bytes.
    Development selections are displayed as supplied, never reselected here.
    Returns the published path and protocol; no notebook cells are executed.
    """
    if not isinstance(status, Mapping) or any(v is not None and not isinstance(v, Mapping)
                                             for v in (development, pilot)):
        raise ValueError("status, development and pilot must be mappings")
    development, pilot = development or {}, pilot or {}
    records = list(records)
    partial = status.get("partial", True)
    result = analyze(records, partial=partial, draws=200 if partial else 2000)
    cells = [_progress(status, result), _conditions(), _intro()]
    example = pilot.get("example_png", status.get("example_png"))
    if example is not None:
        data = example if isinstance(example, bytes) else Path(example).read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("invalid four-corner PNG artifact")
        cells.append(_png("example", "Recorded four-corner grid example", data))
    cells += [_pilot(pilot), *_development(result, development), *_audits(records, result)]
    risk = _risk_plot(records, result)
    if risk is not None:
        cells.append(risk)
    cells += [_effects(result), *_inverses(result), _conclusion(result)]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={"protocol": PROTOCOL})
    nbformat.validate(notebook)
    data = nbformat.writes(notebook).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temp).unlink(missing_ok=True)
    return dict(notebook=str(path), protocol=PROTOCOL)
