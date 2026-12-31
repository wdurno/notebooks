"""Plan 25: stop, resume, render and inspect from a single CLI."""

from __future__ import annotations

import argparse
from contextlib import suppress
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile

from src.artifacts import _atomic_write_json
from .campaign_state import (Campaign, DEFAULT_CACHE, Pause, ROOT, VIEWER_RELEASE, file_hash,
                             read, source_metadata)
from .report import publish

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "plan25_results.ipynb"
VIEWER_KEYS = ("sde-small", "sde", "sde-large", "tracking", "adapter", "whole", "whole-global")
SCENE_REVISION = "-v2"


def _format_export(c, path, filename, width, camera, browser, checks, *, quiet_hold=None):
    from .media import inspect

    build = path / "exported"
    digest = file_hash(filename)
    command = [sys.executable, "-m", "mathematical_art.rendering.render", "export",
               str(filename), str(build), "--expected-scene-sha256", digest,
               "--width", str(width), "--camera", camera, "--burn-captions"]
    if browser:
        command += ["--browser", browser]
    if camera == "cinematic":
        command += ["--no-contour"]
    if not build.exists() and not (path / "film.mp4").exists():
        with (path / "render.log").open("ab") as logs:
            process = subprocess.Popen(command, cwd=ROOT, stdout=logs, stderr=logs, start_new_session=True)
            try:
                while process.poll() is None:
                    checks("Capturing frames")
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                import os
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                raise
            if process.returncode:
                raise RuntimeError(f"Video export failed; inspect {path / 'render.log'}")
    if build.exists():
        read(build / "manifest.json")
        for p in build.iterdir():
            if p.name == "COMPLETED":
                p.unlink()
            else:
                p.replace(path / ("capture.json" if p.name == "manifest.json" else p.name))
        build.rmdir()
    data = inspect(path / "film.mp4", read(filename)["duration"], width, width*16//9, 30,
                   quiet_hold=quiet_hold)
    if read(path / "capture.json")["scene_sha256"] != digest:
        raise ValueError("Export was captured with a different scene")
    _atomic_write_json(path / "decoded.json", data)


def _library(path, destinations, settings, *, collection=None):
    from .rendering.descriptions import LANDSCAPE_KEYS, descriptions
    from .rendering.render import ASSETS, HERE as RENDER, VENDOR

    package = path / "site"
    package.mkdir(exist_ok=True)
    readme = ("# Crosswind | Fisher Geometry in Motion\n\n"
              "Start a local server in this directory: `python -m http.server 8765 --bind 127.0.0.1`. "
              "Open http://127.0.0.1:8765 to select a scene. No network access, training or "
              "checkpoints are needed. Three.js and Lucide licenses are in the vendor directory.\n")
    (package / "README.md").write_text(readme)
    # Each page is a complete, standalone viewer with its own immutable scene.
    # Deduplicate shared source and libraries inside the delivered bundle.
    (package / "assets").mkdir(exist_ok=True)
    for f in ASSETS:
        shutil.copy2(RENDER / f, package / "assets" / f)
    shutil.copytree(VENDOR, package / "vendor", dirs_exist_ok=True)
    items = []
    for key, directory in destinations.items():
        target = package / key
        target.mkdir(exist_ok=True)
        content = (RENDER / "index.html").read_text()
        content = content.replace('"/assets/', '"../assets/').replace('"/vendor/', '"../vendor/')
        (target / "index.html").write_text(content)
        packet = read(directory / "scene.json")
        if "descriptionSections" not in packet:
            packet["descriptionSections"] = descriptions(key, packet, settings)
        _atomic_write_json(target / "scene.json", packet)
        group = next((chosen for prefix, chosen in (collection or {}).items()
                      if key.startswith(prefix)), None)
        if key in LANDSCAPE_KEYS:
            group = next(k for k in destinations if k in LANDSCAPE_KEYS)
        if group is None or key == group:
            label = packet["title"] if group else f'{packet["title"]} · {packet["subtitle"]}'
            items.append(f'<li><a href="{key}/">{label}</a></li>')
    (package / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="dark"><title>Crosswind</title>'
        '<style>body{font:16px system-ui;background:#09141c;color:#f2e9d7;margin:12vh auto;'
        'max-width:650px;padding:0 24px}a{color:#9ce5d9}li{padding:8px}h1{font-size:2.9rem;letter-spacing:0}</style>'
        '<h1>Crosswind</h1><ol>' + "".join(items) + '</ol></html>')
    with zipfile.ZipFile(path / "crosswind-viewer.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(package.rglob("*")):
            if p.is_file():
                archive.write(p, p.relative_to(package))


def package_viewer(c):
    """Publish a new viewer from verified scenes without touching the run ledger."""
    with c.writer():
        scenes = {key: c.verified("scenes", key + SCENE_REVISION) for key in VIEWER_KEYS}
        missing = [key for key, directory in scenes.items() if directory is None]
        if missing:
            raise ValueError(f"Viewer requires sealed scenes: {', '.join(missing)}")
        inputs = {str(p.relative_to(c.top)): file_hash(p / "manifest.json") for p in scenes.values()}
        if c.verified("renders", VIEWER_RELEASE, inputs) is None:
            with c.unit("renders", VIEWER_RELEASE, inputs=inputs, environment=source_metadata(),
                        progress=False) as path:
                _library(path, scenes, c.settings)
        return c.path("renders", VIEWER_RELEASE)


def execute(c, args):
    import numpy as np
    import torch

    from .crosswind import Rollout, rollout
    from .learn import (adapter_phase, foundation_phase, full_phase, inset_from, tracking_inset,
                        whole_scene)
    from .measure import audit_phase, exact_panel, sde_phase, teacher_phase, write_findings
    from .scenes import technical_scene

    torch.set_num_threads(args.threads)
    # Small sequential forwards are quicker on CPU than crossing the CUDA
    # boundary at every game tick. The render records its own WebGL device.
    environment = {**source_metadata(), "python": sys.version, "numpy": np.__version__,
                   "torch": str(torch.__version__), "device": "cpu", "torch_threads": args.threads,
                   "cuda_version": torch.version.cuda,
                   "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "policy_dtype": "float32", "geometry_dtype": "float64", "peak_training_vram": 0}
    cfg = c.settings
    last_publish = -1000

    def refresh():
        nonlocal last_publish
        try:
            publish(c, args.notebook)
            last_publish = time.monotonic()
        except Exception as exc:
            print(f"Notebook publication failed; raw artifacts retained: {exc}", file=sys.stderr, flush=True)

    def heartbeat(detail, *, reserve=False):
        c.write_status(detail=detail)
        if time.monotonic() - last_publish > 220:
            refresh()
        c.check(reserve=reserve)

    def do(kind, name, fn, *, dependencies=(), seed_names=(), versions=None):
        inputs = {str(p.relative_to(c.top)): file_hash(p / "manifest.json") for p in dependencies}
        inputs.update(versions or {})
        cached = c.verified(kind, name, inputs)
        if cached is not None:
            print(f"Verified {kind}/{name}", flush=True)
            return cached
        use_reserve = name in {"viewer", "replay-check"}
        c.check(reserve=use_reserve)
        print(f"Starting {kind}/{name}", flush=True)
        mapped = {n: c.seed(n) for n in seed_names}
        before = time.monotonic()
        with c.unit(kind, name, inputs=inputs, environment=environment, seeds=mapped) as path:
            refresh()
            fn(path, mapped)
        print(f"Sealed {kind}/{name} in {time.monotonic()-before:.1f} s", flush=True)
        refresh()
        return c.path(kind, name)

    def scene_unit(name, fn, *, dependencies=(), seed_names=()):
        def make(path, named):
            data = fn(path)
            data["meta"].update(campaign=c.run_id, seed_map=named, source=environment["commit"],
                                scene_schema=1, camera="authored orthographic")
            _atomic_write_json(path / "scene.json", data)
        # Preview scenes from the numerical pass predate the accepted-sample
        # viewer clock. Keep them and publish the corrected clock as a new unit.
        return do("scenes", name + SCENE_REVISION, make, dependencies=dependencies, seed_names=seed_names)

    def render_unit(name, src, width, camera):
        return do("renders", name,
                  lambda p, _: _format_export(c, p, src / "scene.json", width, camera,
                       args.browser, lambda _: heartbeat(f"Capturing {name}", reserve=name=="replay-check")),
                  dependencies=(src,), versions={"width": width, "camera": camera})

    width = 360 if args.smoke else 720
    refresh()
    if not args.numerics_only:
        def make_tech(_):
            packet = technical_scene()
            logical = rollout("scripted", [c.seed("technical-layout")], policy_id="scripted fixture")
            packet["inset"] = inset_from(logical)
            return packet
        fixture = scene_unit("proof", make_tech, seed_names=("technical-layout",))
        technical = render_unit("moving-proof", fixture, 360, "fixed")
        do("runs", "technical", lambda p, _: write_findings(
            p, "**The first moving proof is a commissioning fixture.** It exercises a separate "
            "scripted game replay and procedural saddle before either is paired with recorded "
            "learning. Both browser and encoded video have been checked."),
            dependencies=(technical,))
    if args.through == "proof":
        refresh()
        return

    foundation = do("runs", "foundation", lambda p,s: foundation_phase(p, cfg, s, heartbeat),
                    seed_names=("foundation","foundation-eval","probe-main","probe-check"))
    if args.through == "foundation":
        refresh()
        return
    geometry = do("runs", "geometry", lambda p,s: audit_phase(p, foundation, s["audit"]),
                  dependencies=(foundation,), seed_names=("audit",))
    sde_names = ("sde-art","sde-check","sde-moments")
    noise = do("runs", "sde", lambda p,s: sde_phase(p, foundation, cfg, s, heartbeat),
               dependencies=(foundation, geometry), seed_names=sde_names)
    def sde_path():
        with np.load(noise / "paths.npz") as r:
            return r["paths"]
    if not args.numerics_only:
        src = scene_unit("draft-sde", lambda _: exact_panel(foundation, noise, cfg, "sde",
                         mesh_paths=(sde_path(),)), dependencies=(foundation, noise), seed_names=sde_names)
        render_unit("draft-sde", src, 360, "fixed")
    tracking = do("runs", "tracking", lambda p,s: teacher_phase(p, foundation, cfg, s["teacher"], heartbeat),
                  dependencies=(foundation, geometry), seed_names=("teacher",))
    def teacher_paths():
        with np.load(tracking / "exact.npz") as a, np.load(tracking / "population.npz") as b:
            return (a["paths"], a["teacher"], b["paths"])

    def chase(path, paths):
        return exact_panel(foundation, tracking, cfg, "tracking", mesh_paths=paths,
                           inset=tracking_inset(path, foundation, tracking, c.seed("chase-replay")))

    if not args.numerics_only:
        src = scene_unit("draft-chase", lambda p: chase(p, (sde_path(), *teacher_paths())),
                         dependencies=(foundation, tracking, noise), seed_names=("teacher","chase-replay"))
        render_unit("draft-chase", src, 360, "cinematic")
    if args.through == "chase":
        refresh()
        return
    adapter = do("runs", "adapter", lambda p,s: adapter_phase(p, foundation, cfg, s, heartbeat),
                 dependencies=(foundation,), seed_names=("adapter","adapter-dev","adapter-eval"))
    full = do("runs", "full", lambda p,s: full_phase(p, foundation, cfg, s, heartbeat),
              dependencies=(foundation,), seed_names=("whole-1","whole-2","whole-eval","endpoint-svd"))
    with np.load(adapter / "adapter.npz") as r:
        bounds = (sde_path(), *teacher_paths(), r["path"])
    scenes = {}
    for key in ("sde-small", "sde", "sde-large"):
        scenes[key] = scene_unit(key, lambda _, k=key: exact_panel(foundation, noise, cfg, k, mesh_paths=bounds),
                                 dependencies=(foundation, noise, tracking, adapter), seed_names=sde_names)
    scenes["tracking"] = scene_unit("tracking", lambda p: chase(p, bounds),
                                    dependencies=(foundation, tracking, noise, adapter),
                                    seed_names=("teacher", "chase-replay"))
    def adapter_scene(_):
        flight = Rollout.load(adapter / "flight-trained.npz")
        best = int(np.argmax(flight.returns[:min(8, len(flight.returns))]))
        return exact_panel(foundation, adapter, cfg, "adapter", mesh_paths=bounds,
                           inset=inset_from(flight, best, label=f"Gold policy · update {cfg['adapter_updates']}"))
    scenes["adapter"] = scene_unit("adapter", adapter_scene,
                                  dependencies=(foundation, tracking, noise, adapter), seed_names=("adapter",))
    for key in ("whole", "whole-global"):
        scenes[key] = scene_unit(key, lambda _, k=key: whole_scene(full, foundation, cfg, global_view=k.endswith("global")),
                                 dependencies=(foundation, full), seed_names=("whole-1","whole-2","endpoint-svd"))
    if args.numerics_only:
        c.write_status(state="paused", detail="Numerics and scenes complete. Exports not requested.")
        refresh()
        return

    # If the endpoint window omits much of the early motion, offer a separate
    # fixed whole-run view in the viewer; the public film keeps the window.
    errors = []
    planned = {"the-chase": ("tracking", width, "cinematic"),
               "free-flight": ("whole", width, "cinematic"),
               "teach-a": ("sde", width, "fixed"),
               "teach-b": ("tracking", width, "fixed"),
               "teach-c": ("adapter", width, "fixed"),
               "teach-full": ("whole", width, "fixed")}
    if not args.smoke:
        planned.update({"master-chase": ("tracking", 1080, "cinematic"),
                        "master-full": ("whole", 1080, "cinematic")})
    actual = {}
    for name, (key, scaling, camera) in planned.items():
        try:
            actual[name] = render_unit(name, scenes[key], scaling, camera)
        except (RuntimeError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
            c.write_status(detail=f"{name} needs a retry; continuing independent exports")
            refresh()
    do("renders", VIEWER_RELEASE, lambda p, _: _library(p, scenes, cfg), dependencies=tuple(scenes.values()))
    if "the-chase" in actual:
        reproduction = render_unit("replay-check", scenes["tracking"], width, "cinematic")
        baseline = actual["the-chase"]
        # Both encodes were checked independently. Compare the scene, key frames
        # and browser-sampled clock values without depending on MP4 mux metadata.
        from PIL import Image
        orig, alt = (read(d / "capture.json") for d in (baseline, reproduction))
        if any(orig[k] != alt[k] for k in ("scene_sha256", "sampled_frames", "camera")):
            errors.append("Training-disabled replay did not reproduce the sampled scene state")
        with Image.open(baseline / "contact.png") as a, Image.open(reproduction / "contact.png") as b:
            mean_difference = float(np.mean(np.abs(np.asarray(a).astype(float)-np.asarray(b).astype(float))))
        if mean_difference > 1.0:
            errors.append(f"Training-disabled decoded frames differed by {mean_difference:.2f} RGB levels")
        _atomic_write_json(c.root / "reproduction.json", {
            "mean_absolute_contact_sheet_rgb": mean_difference,
            "same_scene": orig["scene_sha256"] == alt["scene_sha256"], "tolerance": 1.0})
    c.write_status(state="partial" if errors else "complete", errors=errors,
                   detail="Independent exports need attention" if errors else "Films, teaching cuts and viewer checked",
                   conclusion=("The exact surface visualizes how much the adapter's predictions change. "
                               "Free Flight makes the limitations visible: only part of a full policy's "
                               "motion survives a fixed 3D projection. Both scenes can be redrawn from "
                               "their saved predictions and game replays without fitting another model."))
    refresh()
    if errors:
        print("\n".join(errors), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "pause", "report", "serve", "package-viewer"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--numerics-only", action="store_true")
    parser.add_argument("--through", choices=("proof", "foundation", "chase", "all"), default="all")
    parser.add_argument("--browser", default=shutil.which("google-chrome"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    mode = "smoke" if args.smoke else "production"
    c = Campaign(args.cache, args.run_id or mode+"-v1",
                 read(args.config or HERE / "configs" / (mode+".json")))
    args.notebook = args.notebook or ((c.root / "smoke.ipynb") if args.smoke else NOTEBOOK)
    if args.command == "status":
        print((c.root / "status.json").read_text())
        return
    if args.command == "pause":
        (c.root / "PAUSE").touch()
        return
    if args.command == "report":
        print(publish(c, args.notebook))
        return
    if args.command == "package-viewer":
        print(package_viewer(c) / "crosswind-viewer.zip")
        return
    if args.command == "serve":
        bundle = c.verified("renders", VIEWER_RELEASE) or c.verified("renders", "viewer")
        if bundle is None:
            parser.error("viewer bundle is not sealed")
        server = ThreadingHTTPServer(
            ("127.0.0.1", args.port),
            lambda *a, **k: SimpleHTTPRequestHandler(*a, directory=bundle / "site", **k))
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        with server, suppress(KeyboardInterrupt):
            server.serve_forever()
        return
    free = shutil.disk_usage(c.top if c.top.exists() else c.top.parent if c.top.parent.exists() else ROOT).free
    if free < c.settings["disk_gib"]*2**30:
        parser.error("Free disk space is below the configured working reserve")

    def stop(signum, frame):
        c.stop = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        with c.open(resume=args.resume):
            execute(c, args)
            if c.status["state"] == "running":
                c.write_status(state="paused", detail=f"Requested {args.through} milestone complete")
                publish(c, args.notebook)
    except Pause as exc:
        publish(c, args.notebook)
        print(str(exc), flush=True)
    except Exception:
        with suppress(Exception):
            publish(c, args.notebook)
        raise


if __name__ == "__main__":
    main()
