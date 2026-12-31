"""Concise Terrain progress and gallery, preserving earlier notebook cells."""

import base64
import os
from pathlib import Path

import nbformat

from src.artifacts import _atomic_write_bytes
from .campaign_state import digest, read


def _cell(key, source, attachments=None):
    cell = nbformat.v4.new_markdown_cell(source, id="terrain-"+key)
    if attachments:
        cell["attachments"] = attachments
    cell.metadata["terrain_signature"] = digest([source, attachments or {}])
    return cell


def _attach(path):
    return {path.name: {"image/png": base64.b64encode(path.read_bytes()).decode("ascii")}}


def publish(c, notebook):
    notebook = Path(notebook)
    nb = nbformat.read(notebook, as_version=4) if notebook.exists() else nbformat.v4.new_notebook()
    status = read(c.root/"status.json")
    minutes = status["active_seconds"]/60
    rows = [_cell("intro", "## 8. Free Flight: The Terrain\n\n"
        "Instead of bending the scene around every turn in the learner's path, this exhibit "
        "draws one broad surface through a cloud of recorded policies. Each point on it is a "
        "possible policy. The gold trail records what the learner actually did; it can leave the terrain.\n\n"
        f"**{status['state'].capitalize()}:** {status.get('detail', 'Preparing')}. "
        f"**{minutes:.1f} active minutes** · `{c.run_id}` · {status['heartbeat']} UTC.")]

    viewer = c.path("renders", "viewer-check")
    comparison = viewer/"stills"/"terrain-comparison.png"
    if (viewer/"COMPLETED").is_file() and comparison.is_file():
        rows.append(_cell("first-look", "### With And Without The Learner\n\n"
            "The same acquisition terrain, with the camera and update held fixed.\n\n"
            f"![Trail-free terrain beside the gold journey](attachment:{comparison.name})",
            _attach(comparison)))
    reports = []
    for name in ("acquisition", "complete"):
        run = c.path("runs", f"fit-{name}")
        if (run/"COMPLETED").is_file():
            reports.append((name.title(), read(run/"blocked.json")["summary"]))
    if reports:
        table = ["| Period | Film bank: affine / quadratic | Diagnostic bank: affine / quadratic |",
                 "|---|---:|---:|"]
        for label, values in reports:
            numbers = [" / ".join(f"{values[d][bank]['relative_to_training_mean']:.1%}"
                       for d in ("affine", "quadratic")) for bank in ("film", "diagnostic")]
            table.append(f"| {label} | {' | '.join(numbers)} |")
        rows.append(_cell("policy", "### How Much Of The Learner Fits?\n\n"+ "\n".join(table)
            + "\n\nThese percentages are reductions in squared prediction error relative to the "
            "fit-set mean, on withheld blocks of 20 updates. They measure reconstruction from two "
            "coordinates, not a forecast or the quality of the 3D drawing."))
    audit = c.path("runs", "display-audit")
    if (audit/"COMPLETED").is_file():
        info = read(audit/"report.json")
        table = ["| Terrain | Projection p50 / p95 | Reconstruction p50 / p95 | Bend weight |",
                 "|---|---:|---:|---:|"]
        for row in info["rows"]:
            def length(kind):
                a = row[kind]
                return f"{a['median']:.1%} / {a['p95']:.1%}" if a["median"] is not None else "Unavailable"
            table.append(f"| {row['label']} | {length('projection')} | {length('metric')} | {row['bending']:g} |")
        plot = audit/"blocked-errors.png"
        body = ("### What The 3D Views Preserve\n\n" + "\n".join(table) + "\n\n"
                "Errors are absolute relative lengths on unused cell diagonals, before camera projection. "
                "Projection locates the actual learner; reconstruction fits the surface's local lengths. "
                "The neutral route in reconstruction is the fitted surrogate, not the recorded gold path."
                f"\n\n[Geometry, folds and reconstruction candidates]({os.path.relpath(audit/'report.json', notebook.parent)})"
                f" · [Blocked prediction errors over time]({os.path.relpath(plot, notebook.parent)})")
        rows.append(_cell("display", body))
    links = []
    for key, label, asset in (
        ("viewer-terrain-v1", "Offline viewer (eight modes)", "crosswind-viewer.zip"),
        ("the-terrain", "The Terrain (20-second public cut)", "film.mp4"),
        ("the-terrain", "Poster", "poster.png"),
        ("master-terrain", "1080p master", "film.mp4"),
        ("study-terrain", "Fixed-camera companion", "film.mp4"),
    ):
        directory = c.path("renders", key)
        if (directory/"COMPLETED").is_file() and (directory/asset).is_file():
            links.append(f"- [{label}]({os.path.relpath(directory/asset, notebook.parent)})")
    if links:
        rows.append(_cell("watch", "### Watch And Explore\n\n" + "\n".join(links) +
            f"\n\nLocal gallery: `python -m mathematical_art.terrain_run serve --run-id {c.run_id}`."))
    replay = c.root/"reproduction.json"
    if replay.is_file():
        result = read(replay)
        rows.append(_cell("replay", "Training-disabled replay " +
            ("was byte-identical to the public cut." if result["bit_identical"]
             else f"had mean decoded RGB difference {result['contact_rgb_mae']:.3f}.")))
    if status["state"] == "complete" and (audit/"COMPLETED").is_file():
        main = next(row for row in info["rows"] if row["key"] == "acquisition-quadratic")
        fine = main["rendering_detail"]["refined"]
        choice = main["rendering_detail"]["candidates"][main["rendering_detail"]["selected_index"]]
        conclusions = ("Start with **Acquisition / Quadratic**. Turn off the trail to see the shape, "
                       "then turn it back on in **Projection** to watch where the learner departs. "
                       f"The metric view's 95th-percentile local length error was {main['metric']['p95']:.1%}, "
                       f"versus {main['projection']['p95']:.1%} for projection. ")
        if fine and fine["selected_index"] is not None:
            finer = fine["candidates"][fine["selected_index"]]
            if all(v["fold_screen"]["complete"] and v["fold_screen"]["nonadjacent_intersections"] == 0
                   for v in (choice, finer)):
                conclusions += ("Neither tested resolution showed a mesh self-intersection. "
                                "That is a check on these meshes, not a claim of global isometry.")
        rows.append(_cell("conclusion", "### Conclusion\n\n"+conclusions))
    banner = _cell("status", f"**Phase 8:** {status['state'].capitalize()} · {minutes:.1f} active "
                          "minutes. [Free Flight: The Terrain](#8-free-flight-the-terrain).")
    existing = [x for x in nb.cells if x.get("id", "").startswith("terrain-")]
    if any(x.metadata.get("terrain_signature") != digest([x.source, x.get("attachments", {})])
           for x in existing):
        notebook = notebook.with_name(notebook.stem+"_live.ipynb")
    original = [x for x in nb.cells if not x.get("id", "").startswith("terrain-")]
    nb.cells = original[:1] + [banner] + original[1:] + rows
    nbformat.validate(nb)
    _atomic_write_bytes(notebook, nbformat.writes(nb).encode())
    return notebook
