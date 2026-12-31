"""Build or verify the Phase 9 exhibit without running any experiment."""

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

from .rendering import render
from .campaign_state import Campaign, file_hash, read


ROUTE = "living-terrain"
BUNDLE = "crosswind-viewer.zip"
MANIFEST = "living-viewer.json"
BASE_RELEASE = "living-gallery"
WIDE_RELEASE = "living-gallery-wide-v2"
SURFACE_RELEASE = "living-gallery-trails-v1"
GAIN_SCENE = "directional-adaptation/scene.json"
PERIODS = ("acquisition", "complete")
METHODS = ("projection", "metric")


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _hashes(files):
    return {name: _digest(content) for name, content in sorted(files.items())}


def _zip_files(source):
    with zipfile.ZipFile(source) as archive:
        files = {}
        seen = set()
        for info in archive.infolist():
            name = info.filename
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name
                    or name.rstrip("/") != path.as_posix() or name in seen):
                raise ValueError(f"Invalid or repeated viewer ZIP path: {name}")
            seen.add(name)
            if not info.is_dir():
                files[name] = archive.read(info)
        return files


def _read(content):
    def invalid(token):
        raise ValueError(f"Invalid JSON number: {token}")

    return json.loads(content, parse_constant=invalid)


def _scene_ids(series):
    ids = set()
    for period in PERIODS:
        part = series["periods"][period]
        stops = part["stops"]
        if not isinstance(stops, list) or not 1 <= len(stops) <= 100:
            raise ValueError(f"{period}: expected one or more measured detail stops")
        for i, stop in enumerate([*stops, part["affine"]]):
            detail = f"{i:02d}" if i < len(stops) else "affine"
            if stop["id"] != detail or not isinstance(stop["label"], str) or not stop["label"].strip():
                raise ValueError(f"{period}: invalid stop {detail}")
            for method in METHODS:
                expected = f"{period}-{detail}-{method}"
                if method == "metric" and stop[method] is None:
                    continue
                if stop[method] != expected:
                    raise ValueError(f"Invalid scene ID for {expected}")
                ids.add(expected)
    if series["default"] not in ids or not re.fullmatch(r"acquisition-\d{2}-projection", series["default"]):
        raise ValueError("Default must be an acquisition projection detail stop")
    return ids


def _validate_packets(files):
    series = _read(files[f"{ROUTE}/series.json"])
    ids = _scene_ids(series)
    expected = {f"{ROUTE}/scenes/{name}.json" for name in ids}
    if {name for name in files if name.startswith(f"{ROUTE}/scenes/")} != expected:
        raise ValueError("Manifest and Living Terrain scene files differ")
    clocks, reconstructions, bounds = {}, {}, {}
    for scene_id in sorted(ids):
        period, detail, method = scene_id.split("-")
        scene = _read(files[f"{ROUTE}/scenes/{scene_id}.json"])
        meta = scene["meta"]
        if any(meta.get(key) != value for key, value in (
            ("sceneKey", ROUTE), ("period", period), ("detail", detail), ("rendering", method),
        )):
            raise ValueError(f"{scene_id}: packet identity disagrees with manifest")
        times = scene["clockTimes"]
        if (len(times) != (201 if period == "acquisition" else 1001) or times[0] != 0 or times[-1] != 1
                or not all(a < b for a, b in zip(times, times[1:]))):
            raise ValueError(f"{scene_id}: invalid accepted-update clock")
        clock = [scene["duration"], scene.get("intro", 0), scene.get("hold", 0), times]
        if clocks.setdefault(period, clock) != clock:
            raise ValueError(f"{scene_id}: clock differs within {period}")
        display_bounds = meta.get("viewBounds")
        if bounds.setdefault((period, method), display_bounds) != display_bounds:
            raise ValueError(f"{scene_id}: inconsistent display bounds across detail stops")
        fidelity = scene["fidelity"]
        valid, eligible = fidelity["valid"], fidelity["eligible"]
        measured = [fidelity[key] for key in ("reconstruction", "median", "p95")]
        if (type(valid) is not int or type(eligible) is not int or not 0 <= valid <= eligible
                or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in measured)
                or any(v is not None and (not valid or v < 0) for v in measured[1:])
                or (None not in measured[1:] and measured[1] > measured[2])):
            raise ValueError(f"{scene_id}: invalid fidelity values or coverage")
        reconstruction = measured[0]
        if reconstructions.setdefault((period, detail), reconstruction) != reconstruction:
            raise ValueError(f"{scene_id}: reconstruction changed with rendering")
    return series, ids


def _is_scene(name):
    return len(PurePosixPath(name).parts) == 2 and name.endswith("/scene.json")


def _sync(path):
    file = os.open(path, os.O_RDONLY)
    try:
        os.fsync(file)
    finally:
        os.close(file)


def package(source_gallery_zip, routes_dir, destination):
    """Add Living Terrain to a Phase 6 gallery; publish beside campaign metadata.

    routes_dir contains series.json and scenes/*.json. Output paths in the
    returned manifest are relative to destination except for path, which
    includes the unit name for report links.
    """
    routes, destination = Path(routes_dir), Path(destination)
    legacy = _zip_files(source_gallery_zip)
    if GAIN_SCENE not in legacy or legacy.get("index.html", b"").count(b"</ol>") != 1:
        raise ValueError("Expected the Phase 6 Crosswind gallery including Directional Adaptation")
    if any(name.startswith(f"{ROUTE}/") for name in legacy):
        raise ValueError("Source gallery already includes Living Terrain")
    files = dict(legacy)
    for name in render.ASSETS:
        files[f"assets/{name}"] = (render.HERE / name).read_bytes()
    files[f"{ROUTE}/index.html"] = files["assets/index.html"].replace(b'"/assets/', b'"../assets/').replace(
        b'"/vendor/', b'"../vendor/')
    files["index.html"] = legacy["index.html"].replace(
        b"</ol>", b'<li><a href="living-terrain/">Free Flight: The Living Terrain</a></li></ol>')
    for source in [routes / "series.json", *sorted((routes / "scenes").glob("*.json"))]:
        files[f"{ROUTE}/{source.relative_to(routes).as_posix()}"] = source.read_bytes()
    return _publish(files, destination)


def package_wide_viewer(campaign):
    """Release the new CSS beside the verified original, without opening the run."""
    with campaign.writer():
        original = campaign.verified("renders", BASE_RELEASE)
        if original is None:
            raise ValueError("The original Living Terrain gallery must be sealed")
        files = _zip_files(original / BUNDLE)
        key = "assets/style.css"
        files[key] = (render.HERE / "style.css").read_bytes()
        inputs = {"original_bundle": file_hash(original / BUNDLE), key: _digest(files[key])}
        path = campaign.verified("renders", WIDE_RELEASE, inputs)
        if path is None:
            with campaign.unit("renders", WIDE_RELEASE, inputs=inputs, progress=False) as stage:
                _publish(files, stage)
        return campaign.path("renders", WIDE_RELEASE)


def _surface_packets(campaign, files):
    import numpy as np

    from .living_drape import follow_mesh

    terrain = Campaign(campaign.top, campaign.settings["source_runs"][2], {})
    terrain.settings = read(terrain.root / "config.json")
    paths = {}

    def require_unit(name, expected):
        source = campaign if name.startswith("9") else terrain
        key = (source.run_id, name)
        if key not in paths:
            paths[key] = source.verified("runs", name)
        result = paths[key]
        if result is None or file_hash(result / "manifest.json") != expected:
            raise ValueError(f"Missing or mismatched source for surface trails: {name}")
        return result

    coordinates = {}
    for name in list(files):
        if not name.startswith(f"{ROUTE}/scenes/"):
            continue
        packet = _read(files[name])
        meta = packet["meta"]
        period, units = meta["period"], meta["source_units"]
        fit = require_unit(f"fit-{period}", units[f"fit-{period}"])
        reference = next((require_unit(k, v) for k, v in units.items() if k.startswith("9b-")), None)
        patch, = (require_unit(k, v) for k, v in units.items() if k.startswith("patch-") or
                  (k.startswith(f"9d-{period}-") and not k.startswith("9d-display-")))
        tag = (period, reference)
        if tag not in coordinates:
            with np.load(fit / "predictions.npz", allow_pickle=False) as data:
                mean, axes = data["mean"], data["axes"]
                coord = {"learner": data["coords"], "replica": (data["cyan"]-mean)@axes}
            if reference is not None:
                with np.load(reference / "selected.npz", allow_pickle=False) as data:
                    coord["fluid"] = (data["predictions"][:len(packet["clockTimes"])]-mean)@axes
            coordinates[tag] = coord
        with np.load(patch / "patch.npz", allow_pickle=False) as data:
            grid = data["grid"]
        surface = (np.asarray(packet["vertices"]).reshape(*packet["shape"], 3), grid,
                   np.asarray(packet["surfaceCellMask"]), np.asarray(packet["surfaceSupport"]))
        shown = []
        for original in packet["tracks"]:
            role = original["role"]
            coords = coordinates[tag][role]
            template = {**original, "times": packet["clockTimes"][:len(coords)]}
            route = follow_mesh(*surface, coords, template)
            if route is not None:
                if meta["rendering"] == "projection":
                    route["label"] += " (on surface)"
                shown.append(route)
        if not shown or shown[0]["role"] != "learner":
            raise ValueError(f"No learner route on the displayed mesh: {name}")
        packet["surfaceTracks"] = shown
        files[name] = json.dumps(packet, allow_nan=False, separators=(",", ":")).encode()


def package_surface_viewer(campaign):
    """Repackage recorded routes on the measured mesh; do not refit the terrain."""
    with campaign.writer():
        original = campaign.verified("renders", WIDE_RELEASE) or campaign.verified("renders", BASE_RELEASE)
        if original is None:
            raise ValueError("The original Living Terrain gallery must be sealed")
        files = _zip_files(original / BUNDLE)
        assets = ("index.html", "viewer.js", "scene.js", "surface.js")
        inputs = {"original_bundle": file_hash(original / BUNDLE),
                  "geometry_code": file_hash(Path(__file__).with_name("living_drape.py")),
                  "builder": file_hash(Path(__file__))}
        for asset in assets:
            key = f"assets/{asset}"
            files[key] = (render.HERE / asset).read_bytes()
            inputs[key] = _digest(files[key])
        path = campaign.verified("renders", SURFACE_RELEASE, inputs)
        if path is None:
            files[f"{ROUTE}/index.html"] = files["assets/index.html"].replace(b'"/assets/', b'"../assets/').replace(
                b'"/vendor/', b'"../vendor/')
            _surface_packets(campaign, files)
            with campaign.unit("renders", SURFACE_RELEASE, inputs=inputs, progress=False) as stage:
                _publish(files, stage)
        return campaign.path("renders", SURFACE_RELEASE)


def _publish(files, destination):
    series, ids = _validate_packets(files)
    result = {
        "schema": 1, "scene_key": ROUTE, "default": series["default"], "scene_count": len(ids),
        "legacy_scene_count": sum(map(_is_scene, files)), "bundle": BUNDLE, "site": "site",
        "scene": f"site/{ROUTE}/", "path": f"{destination.name}/{BUNDLE}", "site_sha256": _hashes(files),
    }
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / MANIFEST
    if marker.is_file():
        saved = _read(marker.read_bytes())
        if {key: saved.get(key) for key in result} != result:
            raise FileExistsError("Published Living Terrain uses different assets or packets")
        if (_digest((destination / BUNDLE).read_bytes()) != saved["bundle_sha256"]
                or not _same_site(destination / "site", files)):
            raise ValueError("Published Living Terrain failed artifact verification")
        return saved
    # Campaign seals the full unit. Recover partial promotion by verifying any
    # output already present before completing the marker.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".living-viewer-") as temp:
        stage = Path(temp)
        for name, blob in files.items():
            path = stage / "site" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        with zipfile.ZipFile(stage / BUNDLE, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, blob in sorted(files.items()):
                archive.writestr(zipfile.ZipInfo(name), blob, compress_type=zipfile.ZIP_DEFLATED)
        if _zip_files(stage / BUNDLE) != files:
            raise ValueError("New ZIP differs from staged site")
        result["bundle_sha256"] = _digest((stage / BUNDLE).read_bytes())
        (stage / MANIFEST).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for path in sorted(stage.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            _sync(path)
        for name in ("site", BUNDLE, MANIFEST):
            target = destination / name
            if target.exists():
                matches = _same_site(target, files) if name == "site" else _zip_files(target) == files
                if not matches:
                    raise FileExistsError(f"Refusing to overwrite mismatched release output: {target}")
                if name == BUNDLE:
                    result["bundle_sha256"] = _digest(target.read_bytes())
                    (stage / MANIFEST).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                    _sync(stage / MANIFEST)
            else:
                os.rename(stage / name, target)
                _sync(destination)
    return result


def _same_site(site, files):
    return {p.relative_to(site).as_posix(): p.read_bytes() for p in site.rglob("*") if p.is_file()} == files


def verify(bundle, *, source_gallery_zip=None, output=None, browser=True, browser_path=None):
    """Check fidelity/clock contracts and optionally exercise the entire ZIP offline."""
    bundle = Path(bundle)
    files = _zip_files(bundle)
    if GAIN_SCENE not in files or f"{ROUTE}/index.html" not in files:
        raise ValueError("Missing Living Terrain or Phase 6 exhibit")
    series, ids = _validate_packets(files)
    if source_gallery_zip is not None:
        legacy = _zip_files(source_gallery_zip)
        for name, blob in legacy.items():
            if name != "index.html" and not name.startswith("assets/") and files.get(name) != blob:
                raise ValueError(f"Prior gallery changed: {name}")
    if browser:
        from .rendering.check_bundle import check

        check(bundle, browser_path or shutil.which("google-chrome"), Path(output) if output is not None else None,
              require_living=True, require_originals=True, require_gain=True, require_landscape=True, require_terrain=True)
    return {"default": series["default"], "scene_count": len(ids), "legacy_scene_count": sum(map(_is_scene, files)),
            "offline_browser": browser}
