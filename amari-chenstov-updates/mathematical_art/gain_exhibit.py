"""Package the Phase 6G illustration from recorded paths, without fitting."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

from src.artifacts import _atomic_write_json
from .campaign_state import file_hash, read
from .measure import bounds_for, geometry_from
from .rendering import render
from .scenes import scene


SCENE_KEY = "directional-adaptation"
DISPLAY_RADIUS = 0.16
ROLES = ("teacher", "scalar", "matrix")
LABELS = ("External teacher", "B: Adaptive scalar", "D: Causal matrix")
COLORS = ("#f3faff", "#ffd477", "#80dbe8")


def _responses(geometry, path, gain, points):
    anchors = path[:-1]
    jacobian = (
        np.sqrt(geometry.offset_information(geometry.offsets(anchors)))[..., None]
        * geometry.offset_jacobian(anchors)
    )
    fisher = geometry.fisher(anchors)
    values, axes = np.linalg.eigh(fisher)
    if (values <= 0).any() or not np.allclose(
        np.swapaxes(jacobian, -1, -2) @ jacobian, fisher, rtol=1e-12, atol=1e-14
    ):
        raise ValueError("The exact lift needs a supported two-dimensional Fisher metric")
    inverse_root = (axes / np.sqrt(values)[:, None, :]) @ axes.transpose(0, 2, 1)
    reference = jacobian @ inverse_root
    response = jacobian @ gain @ inverse_root
    lengths = np.linalg.svd(response, compute_uv=False)
    if not np.isfinite(lengths).all():
        raise ValueError("Nonfinite response lengths")
    return [
        {"center": point.tolist(), "reference": base.T.tolist(), "response": acted.T.tolist(),
         "semiaxes": length.tolist()}
        for point, base, acted, length in zip(points[:-1], reference, response, lengths)
    ]


def _packet(run_dir, foundation, provenance):
    with np.load(run_dir / "exhibit-input.npz", allow_pickle=False) as source:
        paths = [np.asarray(source[role], dtype=np.float64) for role in ROLES]
        gains = [np.asarray(source[f"gain_{role}"], dtype=np.float64) for role in ROLES[1:]]
    samples = paths[0].shape[0] if paths[0].ndim == 2 else 0
    if (samples < 2 or any(x.shape != (samples, 2) for x in paths)
            or any(g.shape != (samples - 1, 2, 2) for g in gains)
            or not all(np.isfinite(x).all() for x in (*paths, *gains))):
        raise ValueError("Expected finite paths (ticks+1, 2) and gains (ticks, 2, 2)")
    scalar = gains[0][:, 0, 0]
    if not np.allclose(gains[0], scalar[:, None, None] * np.eye(2), atol=1e-14, rtol=1e-12):
        raise ValueError("The scalar learner's stored gain must be a scalar multiple of I")
    geometry = geometry_from(foundation)
    if geometry.kappa == 0:
        raise ValueError("Expected the coupled two-parameter saddle")
    lower, upper, _ = bounds_for(geometry, *paths)
    domain = np.stack(np.meshgrid(*(np.linspace(lo, hi, 41) for lo, hi in zip(lower, upper))), axis=-1)
    mesh = geometry.lift_direct(domain)
    lifted = [geometry.lift_direct(x) for x in paths]
    clock = np.linspace(0, 1, samples).tolist()
    tracks = [
        {"label": label, "color": color, "role": role, "points": points.tolist(),
         "times": clock, "width": 2.2, "opacity": opacity}
        for role, label, color, points, opacity in zip(ROLES, LABELS, COLORS, lifted, (.65, .93, .93))
    ]
    packet = scene(
        "Directional Adaptation", "One moving teacher, two ways to listen",
        "A gain changes how much of a fresh proposal a learner uses.",
        mesh, tracks, 24, {"sceneKey": SCENE_KEY, "phase": "6G", "clock": "Paired learning clock",
                           "run": run_dir.name, **provenance},
    )
    packet.update(
        kind=SCENE_KEY, intro=0, hold=0, clockTimes=clock,
        gainResponse={"radius": DISPLAY_RADIUS, **{
            role: _responses(geometry, path, gain, points)
            for role, path, gain, points in zip(ROLES[1:], paths[1:], gains, lifted[1:])
        }},
        descriptionSections=[
            {"heading": "One teacher, two learners",
             "text": "The white path is a teacher moving back and forth along one direction in the policy chart. "
                     "Both learners see the same batch draws. B accepts the same fraction of a fresh proposal in every "
                     "local direction; D can accept more in one direction than another. The paths are recorded updates, "
                     "not averaged over trials."},
            {"heading": "What the rings measure",
             "text": "Each gray ring starts as the same small circle in Fisher units at that learner's current anchor. "
                     "The colored shape is its local response to the gain for the next update. A scalar keeps the circle "
                     "round in the tangent plane; the matrix may leave a circle, an ellipse, a line or a point. "
                     "These are responses to hypothetical perturbations, not confidence regions or the realized step."},
            {"heading": "The saddle",
             "text": "The surface is the exact conditional Fisher geometry of a two-parameter categorical policy "
                     "on a fixed bank of Crosswind states. The recorded coordinates are lifted by integrating the "
                     "three group arc lengths. At each anchor, the tangent response is DX K F^{-1/2} applied to the "
                     "circle; the reference uses K = I. Both gains and both references share a display scale. "
                     "The rings disappear at the last checkpoint because it has no outgoing update."},
        ],
    )
    return packet


def _gallery_files(source):
    if source.is_dir() and not (source / "index.html").is_file():
        source = source / "site" if (source / "site" / "index.html").is_file() else source / "crosswind-viewer.zip"

    def wanted(name):
        parts = PurePosixPath(name).parts
        if PurePosixPath(name).is_absolute() or ".." in parts:
            raise ValueError("Invalid path in legacy gallery")
        return name in {"index.html", "README.md"} or parts[0] == "vendor" or (
            len(parts) == 2 and parts[1] == "scene.json")

    if source.is_dir():
        return {p.relative_to(source).as_posix(): p.read_bytes()
                for p in source.rglob("*") if p.is_file() and wanted(p.relative_to(source).as_posix())}
    with zipfile.ZipFile(source) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir() and wanted(info.filename)]
        if len(set(names)) != len(names):
            raise ValueError("Legacy gallery contains duplicate files")
        return {name: archive.read(name) for name in names}


def _digest_files(files):
    return {name: hashlib.sha256(blob).hexdigest() for name, blob in sorted(files.items())}


def _sync(path):
    """Flush a file or directory entry before publishing the release."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _campaign_stage(destination):
    if destination.parent.name != ".incomplete":
        return False
    if not ((destination / "unit.json").is_file() and (destination / "started.json").is_file()):
        return False
    unit = read(destination / "unit.json")
    return unit.get("kind") == "runs" and unit.get("name") == destination.name == "6g-viewer"


def create_gain_exhibit(run_dir, destination, foundation, phase8_gallery):
    """Publish a complete bundle; relative paths in the result are rooted at destination.

    Destination may be a new directory or the reserved Phase 6G campaign stage.
    On resume, reuse a completed release only if its inputs and files agree.
    """
    run_dir, destination, foundation, phase8_gallery = map(
        Path, (run_dir, destination, foundation, phase8_gallery))
    if _campaign_stage(destination):
        result = create_gain_exhibit(run_dir, destination / "gallery", foundation, phase8_gallery)
        # The old serve command points to the unit's site/; a relative link
        # survives Campaign.unit's atomic rename while keeping one site copy.
        site = destination / "site"
        target = Path("gallery") / result["site"]
        if not site.exists() and not site.is_symlink():
            site.symlink_to(target, target_is_directory=True)
            _sync(destination)
        if not site.is_symlink() or site.readlink() != target:
            raise FileExistsError(f"Expected a relative gallery site link at {site}")
        if (run_dir/"unit.json").exists() and read(run_dir/"unit.json").get("name") == "6g-illustration":
            check = [sys.executable, "-m", "mathematical_art.rendering.check_bundle",
                     str(destination/"gallery"/result["bundle"]), "--gain",
                     "--output", str(destination/"stills")]
            if result["legacy_scene_count"] == 19:
                check += ["--originals", "--landscape", "--terrain"]
            with (destination/"browser.log").open("wb") as out:
                subprocess.run(check, stdout=out, stderr=subprocess.STDOUT, timeout=300, check=True)
            result["offline_checks"] = ["desktop", "phone", "legacy scenes"]
        return {**result, **{k: f"gallery/{result[k]}" for k in ("site", "scene", "bundle")},
                "path": f"{destination.name}/gallery/{result['bundle']}"}
    files = _gallery_files(phase8_gallery)
    legacy = {name: blob for name, blob in files.items() if name.endswith("/scene.json")}
    entry = f"{SCENE_KEY}/scene.json"
    if not legacy or entry in legacy or files.get("index.html", b"").count(b"</ol>") != 1:
        raise ValueError("Expected an earlier Crosswind gallery with an exhibit list")
    for prefix, spec in (("vendor/", render.THREE), ("vendor/lucide/", render.LUCIDE)):
        if any(prefix + name not in files for name in spec[2]):
            raise ValueError("The prior gallery is missing pinned offline viewer dependencies")
    assets = {f"assets/{name}": (render.HERE / name).read_bytes() for name in render.ASSETS}
    identity = {
        "input_sha256": file_hash(run_dir / "exhibit-input.npz"),
        "probe_hash": file_hash(foundation / "probes.npz"),
        "builder_sha256": file_hash(Path(__file__)),
        "legacy_gallery": _digest_files(files),
        "renderer": _digest_files(assets),
    }
    bundle = "crosswind-viewer.zip"
    if (destination / "COMPLETED").is_file():
        result = read(destination / "manifest.json")
        if result["inputs"] != identity:
            raise FileExistsError("Completed gain exhibit uses different inputs or viewer assets")
        if (file_hash(destination / bundle) != result["bundle_sha256"]
                or any(file_hash(destination / "site" / file) != digest
                       for file, digest in result["site_sha256"].items())):
            raise ValueError("Completed gain exhibit failed artifact verification")
        return result
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to replace the nonempty directory {destination}")

    packet = _packet(run_dir, foundation, {k: identity[k] for k in ("input_sha256", "probe_hash")})
    files[entry] = json.dumps(packet, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    files["index.html"] = files["index.html"].replace(
        b"</ol>", b'<li><a href="directional-adaptation/">Directional Adaptation</a></li></ol>')
    template = assets["assets/index.html"].replace(b'"/assets/', b'"../assets/').replace(b'"/vendor/', b'"../vendor/')
    for name in (*legacy, entry):
        files[str(PurePosixPath(name).with_name("index.html"))] = template
    files.update(assets)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temporary:
        staging = Path(temporary) / "release"
        for name, blob in files.items():
            path = staging / "site" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        with zipfile.ZipFile(staging / bundle, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(files):
                archive.write(staging / "site" / name, name)
        result = {
            "schema": 1, "scene_key": SCENE_KEY, "scene": f"site/{entry}",
            "site": "site", "bundle": bundle, "ticks": len(packet["clockTimes"]) - 1,
            "inputs": identity, "legacy_scene_count": len(legacy),
            "site_sha256": _digest_files(files), "bundle_sha256": file_hash(staging / bundle),
        }
        _atomic_write_json(staging / "manifest.json", result)
        (staging / "COMPLETED").touch()
        for path in sorted(staging.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            _sync(path)
        _sync(staging)
        staging.rename(destination)
        _sync(destination.parent)
    return result
