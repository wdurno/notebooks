"""Lightweight live notebook for the separately versioned Living Terrain."""

import base64
import os
from pathlib import Path

import nbformat

from src.artifacts import _atomic_write_bytes
from .campaign_state import digest, read
from .living_viewer import BASE_RELEASE, SURFACE_RELEASE, WIDE_RELEASE


def publish(c, notebook):
    notebook = Path(notebook)
    initial = notebook.read_bytes() if notebook.exists() else None
    nb = nbformat.reads(initial.decode(), as_version=4) if initial else nbformat.v4.new_notebook()

    def pct(value):
        return "Unavailable" if value is None else f"{value:.1%}"

    def link(path):
        return os.path.relpath(path, notebook.parent)

    def cell(key, source, image=None):
        item = nbformat.v4.new_markdown_cell(source, id="living-"+key)
        if image is not None:
            item.attachments = {image.name: {"image/png": base64.b64encode(image.read_bytes()).decode()}}
        item.metadata["living_signature"] = digest([source, item.get("attachments", {})])
        return item

    def artifact(name, file):
        unit = c.path("runs", name)
        return unit/file if (unit/"COMPLETED").exists() and (unit/file).exists() else None

    status = read(c.root/"status.json")
    spent = status["active_seconds"]/60
    stage = status.get("stage", "9A")
    banner = cell("status", f"**Phase 9: {stage} / {status['state']}** · {spent:.1f} / 300 active minutes. "
                  "[Free Flight: The Living Terrain](#9-free-flight-the-living-terrain)")
    rows = [cell("intro", "## 9. Free Flight: The Living Terrain\n\n"
                 "Gold records how one glider learned. White asks how the same update rule moves "
                 "when the random gradient moments are averaged. The detail slider changes the "
                 "terrain beneath them without refitting either path.\n\n"
                 f"**{stage} / {status['state']}** · **{spent:.1f} / 300 active minutes** · "
                 f"{status.get('detail', '')}")]
    profile = artifact("9a-profile", "profile.json")
    if profile:
        doc = read(profile)
        rows.append(cell("profile", f"**Measured flow profile:** {doc['seconds_per_tick']:.3f} s "
                         f"per original update at J={doc['J']}, h={doc['h']:g}. "
                         f"Initial estimate for the four full reference paths: "
                         f"{doc['full_reference_minutes']:.1f} minutes."))
    selected = artifact("9d-scenes", "study.json")
    checked = c.path("renders", "living-check")
    for key, label in (("acquisition", "First 200 updates"), ("complete", "All 1,000 updates")):
        ref = artifact("9b-"+key+"-refined", "reference.json") or artifact("9b-"+key, "reference.json")
        if ref:
            r = read(ref)
            lines = [f"**{label}: {r['label']}.** J={r['J']}, h={r['h']:g}; "
                     f"reference reaches update {r['stop']}.",
                     "", "| Check | RMS, film / diagnostic | p95, film / diagnostic |",
                     "|---|---:|---:|"]
            for k, banks in r["checks"].items():
                rms, p95 = (" / ".join(pct(banks[b]["relative"][stat]) for b in ("film", "diagnostic"))
                            for stat in ("rms", "p95"))
                lines.append(f"| {k.title()} | {rms} | {p95} |")
            lines += ["", "Both are normalized by gold's RMS prediction displacement from initialization. "
                     "The tolerances for the fluid label are 5% RMS and 10% p95 per bank and check; "
                     "neither is a statistical confidence interval."]
            rows.append(cell("reference-"+key, "\n".join(lines)))
    if not selected:
        fits = ["| Window | Quadratic: primary / diagnostic | Most detailed: primary / diagnostic |",
                "|---|---:|---:|"]
        for key, title in (("acquisition", "Acquisition"), ("complete", "Complete")):
            summary = artifact("9c-"+key, "blocked.json")
            if summary:
                data = read(summary)["summary"]
                last = max(k for k in data if k.startswith("spline"))
                values = {name: " / ".join(pct(data[name][bank]["relative_to_training_mean"])
                          for bank in ("film", "diagnostic")) for name in ("quadratic", last)}
                fits.append(f"| {title} | {values['quadratic']} | {values[last]} |")
        if len(fits) > 2:
            rows.append(cell("fit", "### Spline Fits So Far\n\n" + "\n".join(fits) +
                        "\n\nThese are blocked prediction reconstruction results. "
                        "Local length distortion is measured separately on the meshes."))
    if selected:
        study = read(selected)
        plot = selected.parent/"fidelity.png"
        start = study["default_metrics"]
        text = (f"### Detail And Fidelity\n\nDefault: **{study['default_label']}**. Prediction "
                f"reconstruction **{pct(start['reconstruction'])}**; median / p95 display "
                f"distortion **{pct(start['median'])} / {pct(start['p95'])}** across "
                f"{start['valid']}/{start['eligible']} eligible interior cells. Turn off both trails "
                "to inspect the silhouette at a fixed camera. Reconstruction is an omitted-block "
                "prediction score; length errors are measured in the 3D drawing, not the screen."
                f"\n\n[All measured stops, support and route coverage]({link(selected)}) · "
                f"[Fixed-camera detail comparison]({link(selected.parent/'contact.png')})")
        if plot.exists():
            text += f"\n\n![Prediction reconstruction and length distortion](attachment:{plot.name})"
        rows.append(cell("fidelity", text, plot if plot.exists() else None))
    releases = (c.path("renders", name) for name in (SURFACE_RELEASE, WIDE_RELEASE, BASE_RELEASE))
    bundle = next((p for p in releases if (p/"COMPLETED").exists()), None)
    if bundle is not None:
        asset = bundle/"crosswind-viewer.zip"
        png = checked/"poster.png"
        text = ("### Explore The Living Terrain\n\n"
                f"[Offline viewer]({link(asset)}) · "
                f"`python -m mathematical_art.living_run serve --run-id {c.run_id}`.\n\n"
                "Projection locates the two paths. Metric reconstruction better preserves local lengths "
                "when the unfolding passes its checks, but its routes are fitted surrogates.")
        if bundle.name == SURFACE_RELEASE:
            text += (" **On-surface trails** opens checked. Uncheck it in Projection to see the "
                     "original policy coordinates instead of the fitted routes.")
        if png.exists():
            text += "\n\n![The Living Terrain poster](attachment:poster.png)"
        rows.append(cell("viewer", text, png if png.exists() else None))
    if status["state"] == "complete":
        conclusion = "### Conclusion\n\n"
        qualified = [period for period in ("acquisition", "complete") if any(
            read(doc)["qualified"] for doc in [artifact("9b-"+period+"-refined", "reference.json") or
                  artifact("9b-"+period, "reference.json")] if doc)]
        if len(qualified) == 2:
            conclusion += ("**Both windows support the estimated fluid-flow label.** Batch-count, step-size "
                           "and independent-repeat checks all passed on both probe banks. This is a "
                           "numerical reference for the recorded Adam training routine, not the mean "
                           "of many gold trajectories.\n\n")
        if selected:
            longer = [r["fidelity"]["reconstruction"] for r in study["rows"]
                      if r["period"] == "complete" and r["method"] == "projection" and r["detail"] != "affine"]
            if longer:
                conclusion += (f"**Detail mattered more in Complete.** Blocked prediction reconstruction "
                               f"went from {pct(longer[0])} at quadratic to {pct(longer[-1])} at the "
                               "most detailed stop. The smooth acquisition projection remains the opening "
                               "view. Try switching to Metric at the same detail to see what projection "
                               "loses in local lengths. ")
            if study["metric_exclusions"]:
                conclusion += ("A failed unfolding stays unavailable; its measured prediction "
                               "projection remains on the dial.")
        rows.append(cell("conclusion", conclusion))
    existing = [x for x in nb.cells if x.get("id", "").startswith("living-")]
    unmodified = all(x.metadata.get("living_signature") == digest([x.source, x.get("attachments", {})])
                     for x in existing)
    if not unmodified or (notebook.exists() and notebook.read_bytes() != initial):
        return publish(c, notebook.with_stem(notebook.stem+"_phase9_live"))
    originals = [x for x in nb.cells if not x.get("id", "").startswith("living-")]
    nb.cells = originals[:1]+[banner]+originals[1:]+rows
    nbformat.validate(nb)
    _atomic_write_bytes(notebook, nbformat.writes(nb).encode())
    return notebook
