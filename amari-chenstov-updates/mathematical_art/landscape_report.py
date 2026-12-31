"""Keep the original exhibit report and append a light Phase 7 section."""

import base64
import os
from pathlib import Path

import nbformat

from src.artifacts import _atomic_write_bytes
from .campaign_state import digest, read


def _section(id_, source, image=None):
    cell = nbformat.v4.new_markdown_cell(source, id=f"landscape-{id_}")
    if image is not None:
        cell.source += f"\n\n![{image.stem.replace('-', ' ')}](attachment:{image.name})"
        cell["attachments"] = {image.name: {"image/png": base64.b64encode(image.read_bytes()).decode()}}
    cell.metadata["landscape_signature"] = digest([cell.source, cell.get("attachments", {})])
    return cell


def publish(c, notebook):
    notebook = Path(notebook)
    nb = nbformat.read(notebook, as_version=4) if notebook.exists() else nbformat.v4.new_notebook()
    status = read(c.root/"status.json")
    minutes = status["active_seconds"]/60
    peak = status.get("peak_process_rss_mib")
    rows = [_section("intro",
        "## 7. Free Flight: The Landscape\n\n"
        "The earlier sheet showed one neighborhood at the end of learning. This exhibit makes "
        "a narrow landscape around the whole journey, asking how the glider would act if its "
        "policy changed a little sideways at each point. The actual gold trail is never smoothed.\n\n"
        f"**{status['state'].capitalize()}:** {status.get('detail', 'Preparing')}. "
        f"**{minutes:.1f} active minutes** · {c.run_id} · {status['heartbeat']} UTC"
        + (f" · current worker peak RSS {peak/1024:.2f} GiB." if peak else "."))]
    poster = c.path("renders", "the-landscape")
    if (poster/"COMPLETED").is_file() and (poster/"thumbnail.png").is_file():
        rows.append(_section("poster", "[Watch the public cut]"
                    f"({os.path.relpath(poster/'film.mp4', notebook.parent)}).", poster/"thumbnail.png"))

    capture = c.path("runs", "capture")
    if (capture/"COMPLETED").exists():
        data = read(capture/"capture.json")
        steps = data["updates"]
        scores = data["held_out"]
        values = [f"- **{label.title()}:** {scores[f'{label}-00000']['crossing_rate']:.1%} "
                  f"to {scores[f'{label}-{steps:05d}']['crossing_rate']:.1%} clean crossings "
                  "on the same held-out flights." for label in ("gold", "cyan")]
        rows.append(_section("recorded", "### The Recorded Flight\n\n"
            + "\n".join(values) + f"\n\nSaved **{steps+1:,}** weight snapshots per learner, "
            "including the starting policy. These runs illustrate a geometry, not a method comparison.",
            capture/"crossing-progress.png"))
    pilot_dir = c.path("runs", "pilot")
    if (pilot_dir/"COMPLETED").exists():
        probe = read(pilot_dir/"pilot.json")
        rows.append(_section("pilot", f"Pilot transverse half-width: **{probe['width']:.3f}** Fisher units "
                             f"(local units at the centerline). {probe['forecast_note']}"))
    audit = c.path("runs", "audit")
    if (audit/"COMPLETED").exists():
        summary = read(audit/"summary.json")
        refined = c.path("runs", "display-refined")
        qualified = read(refined/"refinement.json") if (refined/"COMPLETED").exists() else {}
        cards = [
            "### Which Shape Can We Trust?\n",
            "The **projection** shows gold and cyan in shared prediction coordinates; "
            "it can shrink distances and hide folds. The **reconstruction** instead fits "
            "short lengths measured on the ribbon; gold can be drawn there only in Observed mode.",
            "",
            "| Ribbon | Projection p50 / p95 error | Reconstruction p50 / p95 error |",
            "|---|---:|---:|",
        ]
        for name, modes in summary["modes"].items():
            def stat(kind):
                fit = qualified.get(name, {})
                d = fit["independent_length"] if kind == "metric" and fit.get("chosen") else modes[kind]["independent_length"]
                return f"{d['median']:.1%} / {d['p95']:.1%}" if d["median"] is not None else "Unavailable"
            cards.append(f"| {name.title()} | {stat('projection')} | {stat('metric')} |")
        smoothed = summary["modes"]["smoothed"]["numerics"]
        scale = smoothed["smoothing"]["selected"]
        interpretation = summary["interpretation"]
        if qualified:
            okay = [name.title() for name in qualified if qualified[name]["chosen"]]
            if okay:
                interpretation = ("The initial reconstructions missed the tail target. A weak bending "
                                  "penalty brought " + " and ".join(okay) + " below both local error targets. "
                                  "That doesn't guarantee a unique shape or prevent distant parts from crossing.")
        cards += ["", interpretation, "", f"The smoothed reference uses Gaussian weights "
                  f"with a spread of **{scale:g} updates**, and keeps the recorded endpoints. "
                  f"Curvature passed the refinement check at **{smoothed['curvature_coverage']:.0%}** "
                  "of smoothed grid points. Neutral shading also indicates where no estimate is shown.",
                  "", "Errors are absolute relative length errors "
                  "on diagonals not used to fit the mesh, before camera projection. The same "
                  "check guided the choice between the two fit variants, so it is a fidelity "
                  "diagnostic, not a fresh confirmation. Colors, "
                  "where shown, use Gaussian curvature from the measured prediction surface, "
                  "not from the apparent bends in the 3D view."]
        chart = (refined/"refined-checks.png" if qualified and all(f["chosen"] for f in qualified.values())
                 else audit/"landscape-checks.png")
        rows.append(_section("fidelity", "\n".join(cards), chart))
        links = f"[Full geometry diagnostics]({os.path.relpath(audit/'summary.json', notebook.parent)})"
        folds = c.path("runs", "display-audit")
        if (folds/"COMPLETED").is_file():
            links += f" · [Fold screen and bending sensitivity]({os.path.relpath(folds/'folds.json', notebook.parent)})"
        if qualified:
            links += (f" · [Final reconstruction checks]({os.path.relpath(refined/'refinement.json', notebook.parent)})"
                      f" · [Initial error maps]({os.path.relpath(audit/'landscape-checks.png', notebook.parent)})")
        rows.append(_section("diagnostics", links))
    links = []
    for key, label, asset in (
        ("viewer-landscape-v2", "Offline viewer (four modes)", "crosswind-viewer.zip"),
        ("the-landscape", "The Landscape", "film.mp4"),
        ("the-landscape", "Poster", "poster.png"),
        ("master-landscape", "1080p master", "film.mp4"),
        ("study-landscape", "Fixed-camera comparison", "film.mp4"),
    ):
        path = c.path("renders", key)
        if (path/"COMPLETED").is_file() and (path/asset).is_file():
            links.append(f"- [{label}]({os.path.relpath(path/asset, notebook.parent)})")
    if links:
        rows.append(_section("watch", "### Watch And Explore\n\n" + "\n".join(links) +
            f"\n\nLocal viewer: `python -m mathematical_art.landscape_run serve --run-id {c.run_id}`."))
    repro = c.root/"reproduction.json"
    if repro.is_file():
        replay = read(repro)
        rows.append(_section("replay", "The training-disabled replay "
            + ("produced a byte-identical film." if replay["bit_identical"] else
               f"had mean decoded contact-sheet error {replay['mean_absolute_contact_sheet_rgb']:.3f} RGB levels.")))
    current = [x for x in nb.cells if x.get("id", "").startswith("landscape-")]
    if any(x.metadata.get("landscape_signature") != digest([x.source, x.get("attachments", {})])
           for x in current):
        notebook = notebook.with_name(notebook.stem + "_live.ipynb")
    originals = [x for x in nb.cells if not x.get("id", "").startswith("landscape-")]
    status_link = _section("status", f"**Phase 7:** {status['state'].capitalize()} · "
        f"{minutes:.1f} active minutes. [Free Flight: The Landscape](#7-free-flight-the-landscape).")
    nb.cells = originals[:1] + [status_link] + originals[1:] + rows
    nbformat.validate(nb)
    _atomic_write_bytes(notebook, nbformat.writes(nb).encode())
    return notebook
