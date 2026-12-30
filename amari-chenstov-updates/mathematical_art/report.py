"""Compact notebook publication from sealed metrics and small preview images."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import shutil

import nbformat

from src.artifacts import _atomic_write_bytes
from .campaign_state import VIEWER_RELEASE, digest, read


ORDER = [
    ("technical", "0. Moving Proof"),
    ("foundation", "1. Crosswind"),
    ("geometry", "2. The Exact Surface"),
    ("sde", "3A. Simulated Noise"),
    ("tracking", "3B. Following a Teacher"),
    ("adapter", "3C. Learning From Rewards"),
    ("full", "4. Free Flight"),
]


def _cell(key, source, attachments=None):
    cell = nbformat.v4.new_markdown_cell(source, id="p25-" + key)
    if attachments:
        cell["attachments"] = attachments
    cell.metadata["plan25_signature"] = digest([source, attachments or {}])
    return cell


def _edited(cell):
    if not cell.get("id", "").startswith("p25-"):
        return False
    return cell.metadata.get("plan25_signature") != digest(
        [cell.source, cell.get("attachments", {})])


def publish(campaign, notebook):
    notebook = Path(notebook)
    status = read(campaign.root / "status.json")
    active = status["active_seconds"]/3600
    free = shutil.disk_usage(campaign.root).free/2**30
    cells = [_cell("intro", (
        "# Crosswind | Fisher Geometry in Motion\n\n"
        "Two views of a glider learning to fly: an exact surface for a two-parameter "
        "policy and a fixed projection of a whole network. The game is unchanged. "
        "The policy, and therefore what it predicts, moves.\n\n"
        f"**{status['state'].capitalize()}** · {status.get('detail', 'Preparing')} · "
        f"{active:.2f} active h / {campaign.settings['active_hours']:g} h ceiling · "
        f"{free:.1f} GiB free\n\n"
        f"Run `{campaign.run_id}` · last heartbeat `{status['heartbeat']}`. "
        "Open this notebook without executing cells."
    ))]
    cells.append(_cell("key", (
        "## How To Read The Films\n\n"
        "**Gold** is the featured path. In 3A it is simulated noise; in 3B it is "
        "the accepted likelihood fit; in 3C and Film 2 it is reward-driven learning. "
        "**White** is the noise-free flow in 3A and an external teacher in 3B. "
        "**Cyan** shows other paths; **lavender** is an expected-loss fit, not the "
        "mean of noisy learners. The inset is a recorded flight at a labeled "
        "checkpoint, not the optimizer's clock. The first surface preserves local "
        "predictive lengths and angles. Film 2's perspective necessarily loses some "
        "changes in predictions. The optional contour on the exact surface marks "
        "equal local changes in action predictions, not a confidence interval.\n\n"
        "Think of the 512 probes as giving every policy the same set of flying "
        "situations. Wherever a small steering adjustment changes the action "
        "probabilities more, it moves farther on the Fisher surface. The probe "
        "states and their weights stay fixed; the policies do not."
    )))
    for key, label in ORDER:
        unit = campaign.path("runs", key)
        findings = unit / "findings.json"
        if (unit / "COMPLETED").is_file() and findings.is_file():
            found = read(findings)
            attachments = {}
            body = found["text"]
            for image in found.get("images", []):
                path = unit / image
                if path.is_file():
                    attachments[path.name] = {
                        "image/png": base64.b64encode(path.read_bytes()).decode("ascii")}
                    body += f"\n\n![{path.stem.replace('-', ' ')}](attachment:{path.name})"
            cells.append(_cell(key, f"## {label}\n\n{body}", attachments))
    names = [
        ("draft-sde", "First moving study"), ("draft-chase", "First cut: The Chase"),
        ("the-chase", "Film 1: The Chase"), ("free-flight", "Film 2: Free Flight"),
        ("teach-a", "Teaching: Simulated Noise"), ("teach-b", "Teaching: Teacher Tracking"),
        ("teach-c", "Teaching: Reward-Only Adapter"), ("teach-full", "Teaching: Free Flight"),
        ("master-chase", "The Chase master"), ("master-full", "Free Flight master"),
    ]
    links, attachments = [], {}
    for key, title in names:
        directory = campaign.path("renders", key)
        if not (directory / "COMPLETED").is_file():
            continue
        video = directory / "film.mp4"
        links.append(f"- [{title}]({os.path.relpath(video, notebook.parent)})")
        if key in {"the-chase", "free-flight"} and (directory / "poster.png").exists():
            path = directory / "poster.png"
            poster = os.path.relpath(path, notebook.parent)
            links[-1] += f" · [poster]({poster})"
            thumb = directory / "thumbnail.png"
            if thumb.exists():
                filename = key + ".png"
                attachments[filename] = {
                    "image/png": base64.b64encode(thumb.read_bytes()).decode("ascii")}
    bundle = campaign.path("renders", VIEWER_RELEASE)
    if not (bundle / "COMPLETED").is_file():
        bundle = campaign.path("renders", "viewer")
    if (bundle / "COMPLETED").is_file():
        zipped = os.path.relpath(bundle / "crosswind-viewer.zip", notebook.parent)
        links.append(f"- [Download offline interactive viewer]({zipped})")
        links.append(f"- Live locally: `python -m mathematical_art.run serve --run-id "
                     f"{campaign.run_id}`, then open the URL printed by the server.")
    gallery = "\n".join(links) if links else "No sealed clips yet."
    if attachments:
        gallery += "\n\n" + " ".join(f"![{name}](attachment:{name})" for name in attachments)
    cells.append(_cell("gallery", f"## Watch And Explore\n\n{gallery}", attachments))
    captures = []
    for key, _ in names:
        unit = campaign.path("renders", key)
        if (unit / "COMPLETED").is_file():
            captures.append(read(unit / "capture.json"))
    if captures:
        count = sum(c["frame_count"] for c in captures)
        total = sum(c["wall_seconds"] for c in captures)
        renderers = ", ".join(sorted({c["renderer"] for c in captures}))
        compute = 0.
        for key, _ in ORDER:
            unit = campaign.path("runs", key)
            if (unit / "COMPLETED").is_file():
                compute += read(unit / "manifest.json")["last_attempt_seconds"]
        timing = (
            f"**{count:,} decoded frames** across the listed cuts; "
            f"capture and encode took {total/60:.1f} minutes in total "
            f"({total/count:.3f} seconds per frame averaged over resolutions). "
            f"The recorded numerical phases took {compute/60:.1f} minutes. "
            "Training and geometry used CPU, with no training VRAM allocation. "
            f"Browser renderer: {renderers}."
        )
        reproduction = campaign.root / "reproduction.json"
        if reproduction.exists():
            replica = read(reproduction)
            timing += (
                " A separate training-disabled export of *The Chase* reproduced the scene "
                f"hash and had a mean absolute decoded-frame difference of "
                f"{replica['mean_absolute_contact_sheet_rgb']:.3f} RGB levels "
                f"(tolerance {replica['tolerance']:.1f})."
            )
        cells.append(_cell("timing", f"## Cost And Reproduction\n\n{timing}"))
    if status["state"] in {"complete", "partial"}:
        cells.append(_cell("conclusion", (
            "## Conclusion\n\n"
            f"{status.get('conclusion', status.get('detail', ''))}\n\n"
            "Art seeds were chosen for legibility. These films do not compare sample "
            "efficiency or show that a Fisher or gain update improves reward learning. "
            "The optional matrix-gain pilot was not run."
        )))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"title": "Crosswind"})
    notebook.parent.mkdir(parents=True, exist_ok=True)
    if notebook.exists():
        old = nbformat.read(notebook, as_version=4)
        if any(_edited(cell) for cell in old.cells):
            notebook = notebook.with_name(notebook.stem + "_live.ipynb")
        else:
            nb.cells.extend(cell for cell in old.cells if not cell.get("id", "").startswith("p25-"))
    nbformat.validate(nb)
    _atomic_write_bytes(notebook, nbformat.writes(nb).encode())
    return notebook
