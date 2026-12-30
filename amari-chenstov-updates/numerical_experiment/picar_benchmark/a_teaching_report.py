"""Append the separate A correction/retention repair; never run the experiment."""

import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

from . import report, storage


_TAG = "plan24_a_teaching"
_SECTIONS = ("intro", "status", "diagnostics", "results", "conclusion")
_CONDITIONS = (("A0", 0, .025), ("A-C", 4, .025),
               ("A-R", 0, .005), ("A-CR", 4, .005))


def _object(path):
    value = storage.read(path) if path.exists() else {}
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected an object")
    if value.get("schema_version", 1) != 1:
        raise ValueError(f"{path}: unsupported schema_version")
    return value


def _sealed(root, key):
    # A pending directory is not evidence, even if its summary already exists.
    folder = root / "units" / key
    if not (folder / "COMPLETED").is_file():
        return None
    receipt = _object(folder / "COMPLETED")
    if "summary.json" not in receipt:
        raise RuntimeError(f"Missing summary checksum: {folder}")
    value = storage.sealed(root, key, verify=True)
    if not isinstance(value, dict) or value.get("schema_version", 1) != 1:
        raise ValueError(f"{folder}: incompatible summary schema")
    return value


def _scalar(value):
    return report._md(value) if isinstance(value, (str, bool)) or report._number(value) else "Not reported"


def _rate(value):
    return f"{value:.1%}" if report._number(value) and 0 <= value <= 1 else "Not reported"


def _check(value):
    return "passed" if value is True else "not met" if value is False else "Not reported"


def _amount(value):
    return f"{value:,.1f}" if report._number(value) else "Not reported"


def _owner(value):
    if isinstance(value, dict):
        settings = [f"{key}: {_scalar(value[key])}" for key in ("stop", "passage", "dock") if key in value]
        return "; ".join(settings) if settings else "Not reported"
    return _scalar(value)


def _label(row):
    label = row.get("label")
    if isinstance(label, str) and label in {condition[0] for condition in _CONDITIONS}:
        return label
    variant = row.get("variant")
    if type(variant) is int and 0 <= variant < len(_CONDITIONS):
        return _CONDITIONS[variant][0]
    return _scalar(label if label is not None else variant)


def _rows(unit):
    rows = unit.get("rows", []) if unit else []
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected a list of result rows")
    return rows


def _rolling(root, key):
    aggregate = _sealed(root, key)
    if aggregate is not None:
        return aggregate
    partials = [_sealed(root, f"{key}-{variant}") for variant in range(4)]
    present = [unit for unit in partials if unit is not None]
    if not present:
        return None
    owners = [unit["owner"] for unit in present if "owner" in unit]
    if owners and any(owner != owners[0] for owner in owners):
        raise ValueError(f"{key}: inconsistent partial owners")
    return dict(rows=[row for unit in present for row in _rows(unit)],
                **({"owner": owners[0]} if owners else {}))


def _diagnostics(unit):
    lines = ["### Saved-data diagnostics", ""]
    if unit is None:
        return "\n".join(lines + ["Pending. No sealed diagnostic unit yet."])
    if isinstance(unit.get("message"), str):
        lines += [report._md(unit["message"]), ""]
    hypotheses = unit.get("hypotheses", {})
    if isinstance(hypotheses, dict):
        hypotheses = [dict(value, name=name) if isinstance(value, dict)
                      else dict(name=name, status=value) for name, value in hypotheses.items()]
    if isinstance(hypotheses, list):
        for hypothesis in hypotheses:
            if isinstance(hypothesis, dict):
                lines.append(f"- {_scalar(hypothesis.get('name', hypothesis.get('hypothesis')))}: "
                             f"{_scalar(hypothesis.get('status'))}. "
                             f"{_scalar(hypothesis.get('message'))}")
    for key, title, fields in (
        ("correction_fit", "Correction fit", (("status", "Status"), ("message", "Finding"),
         ("motor_error_before", "Training motor MSE before"), ("motor_error_after", "Training motor MSE after"),
         ("heldout_motor_error_before", "Held-out motor MSE before"),
         ("heldout_motor_error", "Held-out motor MSE after"), ("latent_error", "Held-out latent MSE"))),
        ("ranking", "Critic ranking", (("status", "Status"), ("message", "Finding"),
         ("correction_preferred_fraction", "Corrections ranked higher"),
         ("mean_advantage", "Mean advantage"))),
        ("provenance", "Saved-data provenance", (("status", "Status"), ("message", "Finding"),
         ("snapshot", "Snapshot"), ("episodes", "Episodes reused"))),
    ):
        data = unit.get(key)
        if isinstance(data, dict):
            values = [f"{label}: {_scalar(data[field])}" for field, label in fields
                      if field in data and not isinstance(data[field], (dict, list))]
            lines += ["", f"**{title}:** " + ("; ".join(values) if values else "Optional details not reported.")]
        else:
            lines += ["", f"**{title}:** {_scalar(data)}."]
    warnings = unit.get("warnings", [])
    if warnings:
        lines += ["", "**Diagnostic warnings:**", "", *[f"- {report._md(w)}" for w in warnings]]
    lines += ["", "These are hypotheses, not established causes. Saved-data fits add optimizer exposures, "
              "not robot observations or teacher attention; they are not deployed performance results."]
    return "\n".join(lines)


def _plot(histories):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.5, 3.5), layout="constrained")
    ax = fig.subplots()
    series = (("generic", "Generic", "#327b90"), ("retained", "Retained owner", "#b85b42"),
              ("dock", "Docking", "#6c8745"))
    for offset, (key, label, color) in enumerate(series):
        points = [(index + (offset - 1) * .25, row[key] * 100)
                  for index, (_, row) in enumerate(histories)
                  if report._number(row.get(key)) and 0 <= row[key] <= 1]
        if points:
            ax.bar([p[0] for p in points], [p[1] for p in points], width=.25, label=label, color=color)
    ax.set(xticks=range(len(histories)), xticklabels=[f"{stage}\n{_label(row)}" for stage, row in histories],
           ylim=(0, 105), ylabel="Success (%)")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncols=3, frameon=False)
    with BytesIO() as stream:
        FigureCanvasAgg(fig).print_png(stream)
        return base64.b64encode(stream.getvalue()).decode("ascii")


def _results(development, validations):
    lines = ["### Paired development outcomes", "",
             "All four conditions retain STM, FD and EWC. Beta changes correction precision; "
             "pi changes EWC, archive blending and ridge scaling together, not EWC alone.", "",
             "| History / condition | Beta / pi | Owner initial / learned / retained | "
             "Generic retained | Docking | Minutes |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    histories, details = [], []

    def append(stage, label, beta, pi, row):
        if row is None:
            lines.append(f"| {stage} / {label} | {beta} / {pi:.3f} | Pending | Pending | Pending | Pending |")
            return
        histories.append((stage, row))
        lines.append(f"| {stage} / {label} | {beta} / {pi:.3f} | "
                     f"{_rate(row.get('initial'))} / {_rate(row.get('acquisition'))} / {_rate(row.get('retained'))} | "
                     f"{_rate(row.get('generic'))} | {_rate(row.get('dock'))} | "
                     f"{_amount(row['seconds'] / 60) if report._number(row.get('seconds')) else 'Not reported'} |")
        details.append(f"- **{stage} / {label}:** timing {_check(row.get('operational'))}; "
                       f"provenance {_check(row.get('provenance_ok'))}; "
                       f"FD/EWC active fits {_scalar(row.get('fd_hits'))}/{_scalar(row.get('ewc_hits'))}; "
                       f"{_scalar(row.get('acquired'))} accepted transitions / "
                       f"{_scalar(row.get('intervals'))} fresh intervals; "
                       f"{_amount(row.get('attention'))} seconds teacher attention; "
                       f"contacts {_rate(row.get('contacts'))}; generic before docking "
                       f"{_rate(row.get('generic_before', row.get('initial_generic')))}.")

    rows = _rows(development)
    for label, beta, pi in _CONDITIONS:
        append("Tune", label, beta, pi, next((row for row in rows if _label(row) == label), None))
    for index, unit in enumerate(validations):
        for row in _rows(unit):
            label = _label(row)
            condition = next((c for c in _CONDITIONS if c[0] == label), None)
            if condition is None:
                raise ValueError(f"Unknown A condition: {label}")
            append(f"Fresh {index + 1}", *condition, row)
    owner_notes = [f"**Fresh block {index + 1} owner:** {_owner(unit.get('owner'))}."
                   for index, unit in enumerate(validations) if unit is not None]
    lines += ["", *owner_notes, "", "Pending cells are not results. Tune histories and fresh blocks are "
              "shown separately; no pooling or significance claim is made. Accepted counts are learning "
              "transitions; fresh intervals are the charged robot exposure, not repeated optimizer fits. "
              "Learned is before docking practice; retained is after it. Generic success ignores the owner's preference."]
    attachments = {}
    if any(report._number(row.get(key)) and 0 <= row[key] <= 1
           for _, row in histories for key in ("generic", "retained", "dock")):
        attachments["a-teaching.png"] = {"image/png": _plot(histories)}
        lines += ["", "![Generic, retained owner and docking success](attachment:a-teaching.png)"]
    if details:
        lines += ["", "<details><summary>Timing, sample counts and numerical checks</summary>", "",
                  *details, "", "</details>"]
    return "\n".join(lines), attachments


def _sections(status, contract, diagnostics, development, selection, validations, verdict):
    intro = ("## A Correction And Retention Repair\n\n"
             "Separate, bounded development repair. The original six-block panel and its admission rule "
             "are unchanged; these results neither replace its A histories nor dispatch Phase 4.\n\n"
             "The former gate required only improvement above A's own start: one extra retained success "
             "out of 24 could pass, while generic competence fell from 22/24 to 1/24. That is a weak "
             "admission gate, not evidence of a useful reference. The practical targets on **both** fresh "
             "development blocks are at least **80% generic**, **60% retained owner success**, and "
             "**70% docking**, plus unchanged timing, provenance and attention checks. The nondefault "
             "owner also needs at least **20 percentage points** personalization improvement.")
    progress = ["### Repair status", "", f"**State:** {_scalar(status.get('state', 'pending'))}."]
    for key, title in (("run_id", "Run"), ("updated_at", "Updated"), ("operation", "Operation"),
                       ("message", "Update"), ("next_job", "Next")):
        if key in status:
            progress += [f"**{title}:** {_scalar(status[key])}."]
    progress += ["", "Contract recorded." if contract else "Repair contract pending."]
    if report._number(status.get("elapsed_hours")):
        progress += [f"**Active repair time:** {status['elapsed_hours']:.2f} / "
                     f"{status.get('stage_limit_hours', 3.):.2f} hours."]
    conclusion = ["### Repair conclusion", ""]
    if selection is None:
        conclusion += ["Development selection pending."]
    else:
        conclusion += [f"**Development nominee:** {_label({'variant': selection.get('selected_variant')})}. "
                       f"**Generic-competence qualification:** {_check(selection.get('qualified'))}.",
                       _scalar(selection.get("message"))]
    if verdict is None:
        conclusion += ["", "**Useful-reference verdict:** pending. Run status alone is not a scientific verdict."]
    else:
        conclusion += ["", f"**Useful-reference verdict:** {_check(verdict.get('passed'))}. "
                       f"**Selected condition:** {_label({'variant': verdict.get('selected_variant')})}.",
                       _scalar(verdict.get("message"))]
        blocks = verdict.get("blocks")
        if type(blocks) is int:
            conclusion += [f"**Fresh blocks recorded in verdict:** {blocks}."]
        elif isinstance(blocks, (list, dict)):
            conclusion += [f"**Fresh blocks recorded in verdict:** {len(blocks)}."]
        reasons = verdict.get("reasons", [])
        if isinstance(reasons, str):
            reasons = [reasons]
        if isinstance(reasons, list):
            conclusion += [f"- {report._md(reason)}" for reason in reasons if isinstance(reason, str)]
        if verdict.get("passed") is False:
            conclusion += ["Further confirmation is held for review; this is an honest negative result, "
                           "not a reason for an unbounded rescue sweep."]
    conclusion += ["", "Selection and these two development checks do not establish statistical significance. "
                   "The original panel remains unchanged; Phase 4 is not dispatched."]
    return dict(intro=(intro, {}), status=("\n\n".join(progress), {}),
                diagnostics=(_diagnostics(diagnostics), {}),
                results=_results(development, validations), conclusion=("\n\n".join(conclusion), {}))


def _digest(cell):
    data = dict(cell, metadata={key: value for key, value in cell["metadata"].items() if key != _TAG})
    if isinstance(data["source"], list):
        data["source"] = "".join(data["source"])
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _refresh(book, sections, *, conflict=False):
    unrelated, seen = [], set()
    for cell in book["cells"]:
        tag = cell["metadata"].get(_TAG)
        if _TAG not in cell["metadata"]:
            if cell.get("id") in {f"plan24-a-teaching-{name}" for name in _SECTIONS}:
                raise RuntimeError("Reserved A teaching cell ID has no ownership metadata")
            unrelated.append(cell)
            continue
        if not conflict:
            section = tag.get("section") if isinstance(tag, dict) else None
            if (section not in _SECTIONS or section in seen or tag.get("digest") != _digest(cell)
                    or cell.get("id") != f"plan24-a-teaching-{section}"):
                raise report._Conflict("an A teaching managed cell was edited")
            seen.add(section)
    for name in _SECTIONS:
        source, attachments = sections[name]
        cell = dict(cell_type="markdown", id=f"plan24-a-teaching-{name}", source=source, metadata={})
        if attachments:
            cell["attachments"] = attachments
        cell["metadata"][_TAG] = dict(section=name, digest=_digest(cell))
        unrelated.append(cell)
    return dict(book, cells=unrelated)


def publish(root: str | Path, note: str | Path) -> Path:
    """Append/refresh five managed cells, returning a sibling path on manual edits.

    The caller waits for the original panel to exit. Only sealed summaries in
    root are read; no parent histories, training, or artifact repair is invoked.
    """
    root, note = Path(root), Path(note)
    if note.suffix != ".ipynb" or note.is_symlink():
        raise ValueError("Expected a regular .ipynb notebook")
    if any((parent / "COMPLETED").exists() for parent in note.resolve().parents):
        raise ValueError("Cannot publish inside completed artifacts")
    raw, book = report._read_notebook(note)
    if raw is None:
        raise FileNotFoundError(f"Existing Plan24 notebook not found: {note}")
    sections = _sections(_object(root / "status.json"), _object(root / "a-teaching-contract.json"),
                         _sealed(root, "a-teaching-diagnostics"), _rolling(root, "a-teaching-development"),
                         _sealed(root, "a-teaching-selection"),
                         [_rolling(root, f"a-teaching-validation-{index}") for index in (0, 1)],
                         _sealed(root, "a-teaching-verdict"))
    try:
        updated = _refresh(book, sections)
    except report._Conflict:
        sibling = note.with_name(f"{note.stem}.a-teaching-conflict-{uuid4().hex[:12]}.ipynb")
        report._write_notebook(sibling, _refresh(book, sections, conflict=True), None)
        return sibling
    report._write_notebook(note, updated, raw)
    return note
