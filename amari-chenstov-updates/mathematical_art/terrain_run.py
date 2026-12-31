"""Plan 25 Phase 8: immutable Terrain measurements, viewer and films."""

import argparse
from contextlib import suppress
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

from src.artifacts import _atomic_write_json
from .campaign_state import Campaign, DEFAULT_CACHE, Pause, file_hash, read, source_metadata
from .landscape_run import VIEWS as LANDSCAPE_VIEWS
from .run import HERE, NOTEBOOK, SCENE_REVISION, VIEWER_KEYS, _format_export, _library
from .terrain_exhibit import (DEFAULT_VIEW, DEGREES, PERIODS, VIEWS, fit_period, measure_patch,
                              verify_capture)
from .terrain_report import publish


RELEASE = "viewer-terrain-v1"
THROUGH = ("fit", "geometry", "display", "scenes", "viewer", "all")


def _check_process(command, log, beat, detail):
    with log.open("ab") as out:
        process = subprocess.Popen(command, stdout=out, stderr=out, start_new_session=True)
        try:
            while process.poll() is None:
                beat(detail, reserve=True)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f"{detail} failed; see {log}")


def execute(c, args, base, previous):
    torch.set_num_threads(args.threads)
    env = {**source_metadata(), "python": sys.version, "numpy": np.__version__,
           "torch": str(torch.__version__), "device": "cpu", "float": "float64",
           "threads": args.threads}
    cfg = c.settings
    last_report = -np.inf

    def refresh():
        nonlocal last_report
        try:
            publish(c, args.notebook)
            last_report = time.monotonic()
        except Exception as exc:
            print(f"Terrain: report refresh failed: {exc}", file=sys.stderr, flush=True)

    def beat(detail, *, reserve=False):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        c.write_status(detail=detail, peak_rss_mib=max(rss, c.status.get("peak_rss_mib", 0)))
        if time.monotonic()-last_report > 230:
            refresh()
        c.check(reserve=reserve)

    def do(kind, name, fn, deps=(), *, reserve=False, extra=None):
        inputs = {str(p.relative_to(c.top)): file_hash(p/"manifest.json") for p in deps}
        inputs.update(extra or {})
        existing = c.verified(kind, name, inputs)
        if existing is not None:
            print(f"Verified {kind}/{name}", flush=True)
            return existing
        c.check(reserve=reserve)
        before = time.monotonic()
        print(f"Starting {kind}/{name}", flush=True)
        with c.unit(kind, name, inputs=inputs, environment=env) as path:
            refresh()
            fn(path)
        print(f"Sealed {kind}/{name} in {time.monotonic()-before:.1f}s", flush=True)
        refresh()
        return c.path(kind, name)

    foundation = base.verified("runs", "foundation")
    capture = previous.verified("runs", "capture")
    if not foundation or not capture:
        raise ValueError("Need both sealed Phase 7 capture and its foundation banks")
    identity = do("runs", "inputs", lambda p: verify_capture(p, capture, foundation),
                  (capture, foundation))
    fits = {period: do("runs", f"fit-{period}", lambda p: fit_period(
        p, capture, foundation, period, beat), (identity, capture, foundation)) for period in PERIODS}
    if args.through == "fit":
        return
    patches = {(period, degree): do("runs", f"patch-{period}-{degree}", lambda p: measure_patch(
        p, capture, foundation, fits[period], degree, cfg, beat), (fits[period], capture, foundation))
        for period in PERIODS for degree in DEGREES}
    if args.through == "geometry":
        return

    from .terrain_exhibit import display_period, packet, presentation_audit

    fine = None
    if not args.smoke:
        fine_cfg = {**cfg, "stations": 61}
        fine = do("runs", "patch-acquisition-quadratic-fine", lambda p: measure_patch(
            p, capture, foundation, fits["acquisition"], "quadratic", fine_cfg, beat, refinement=True),
            (fits["acquisition"], capture, foundation, patches["acquisition", "quadratic"]))
    displays = {period: do("runs", f"display-{period}", lambda p: display_period(
        p, fits[period], {d: patches[period, d] for d in DEGREES}, beat,
        bending_weights=cfg["bending"],
        refined_patch=fine if period == "acquisition" else None),
        (fits[period], *(patches[period, d] for d in DEGREES)) +
        ((fine,) if fine and period == "acquisition" else ())) for period in PERIODS}
    audit = do("runs", "display-audit", lambda p: presentation_audit(p, fits, patches, displays),
               (*fits.values(), *patches.values(), *displays.values()))
    if args.through == "display":
        return
    packets = {}
    for key in VIEWS:
        _, period, degree, _ = key.split("-")
        packets[key] = do("scenes", key, lambda p: _atomic_write_json(
            p/"scene.json", packet(key, c.run_id, env, identity, fits[period],
                                   patches[period, degree], displays[period], audit, cfg)),
            (identity, fits[period], patches[period, degree], displays[period], audit))
    if args.through == "scenes":
        return
    originals = {}
    if not args.smoke:
        for key in VIEWER_KEYS:
            src = base.verified("scenes", key+SCENE_REVISION)
            if src:
                originals[key] = src
        for key in LANDSCAPE_VIEWS:
            src = previous.verified("scenes", key+("-v2" if key.endswith("-metric") else ""))
            if src:
                originals[key] = src
    ordered = {DEFAULT_VIEW: packets[DEFAULT_VIEW], **packets}
    gallery = {**originals, **ordered}
    bundle = do("renders", RELEASE, lambda p: _library(
        p, gallery, base.settings, collection={"terrain-": DEFAULT_VIEW}),
        tuple(gallery.values()), reserve=True)

    def inspect_viewer(path):
        command = [sys.executable, "-m", "mathematical_art.rendering.check_bundle",
                   str(bundle/"crosswind-viewer.zip"), "--terrain", "--output", str(path/"stills")]
        if args.browser:
            command += ["--browser", args.browser]
        if len(originals) == len(VIEWER_KEYS)+len(LANDSCAPE_VIEWS):
            command += ["--originals", "--landscape"]
        _check_process(command, path/"browser.log", beat, "Checking the isolated Terrain viewer")
        from PIL import Image
        stills = path/"stills"
        with Image.open(stills/f"{DEFAULT_VIEW}-1280-trail-off.png") as a, Image.open(
                stills/f"{DEFAULT_VIEW}-1280.png") as b:
            left, right = a.convert("RGB"), b.convert("RGB")
            left.thumbnail((380, 700))
            right.thumbnail((380, 700))
            image = Image.new("RGB", (left.width+right.width+10, max(left.height, right.height)), "#0b171d")
            image.paste(left, (0, 0))
            image.paste(right, (left.width+10, 0))
            image.save(stills/"terrain-comparison.png")
        _atomic_write_json(path/"verification.json", {"desktop": [1280, 1000], "phone": [390, 844],
                           "scenes": list(gallery), "terrain": list(packets)})

    do("renders", "viewer-check", inspect_viewer, (bundle,), reserve=True)
    if args.through == "viewer":
        return
    preferred = args.film_view or DEFAULT_VIEW
    mode = "metric" if preferred.endswith("projection") else "projection"
    companion = preferred.rsplit("-", 1)[0]+"-"+mode
    quiet_hold = min(.5, cfg["duration"]/4)

    def movie(name, key, width, camera):
        src = packets[key]
        return do("renders", name, lambda p: _format_export(c, p, src/"scene.json", width,
            camera, args.browser, lambda _: beat(f"Exporting {name}", reserve=True),
            quiet_hold=quiet_hold), (src,),
            reserve=True, extra={"width": width, "camera": camera})

    width = 360 if args.smoke else 720
    public = movie("the-terrain", preferred, width, "cinematic")
    clips = [public]
    if not args.smoke:
        clips.append(movie("master-terrain", preferred, 1080, "cinematic"))
        clips.append(movie("study-terrain", companion, width, "fixed"))
    replay = movie("replay-terrain", preferred, width, "cinematic")
    from PIL import Image
    with Image.open(public/"contact.png") as a, Image.open(replay/"contact.png") as b:
        contact_error = float(np.mean(np.abs(np.asarray(a).astype(float)-np.asarray(b).astype(float))))
    a, b = (read(p/"capture.json") for p in (public, replay))
    checks = {"same_scene_and_clock": all(a[k] == b[k] for k in
              ("scene_sha256", "sampled_frames", "camera")), "contact_rgb_mae": contact_error,
              "bit_identical": file_hash(public/"film.mp4") == file_hash(replay/"film.mp4")}
    from .media import inspect
    for clip in clips:
        decoded = read(clip/"decoded.json")
        validated = inspect(clip/"film.mp4", cfg["duration"], *decoded["dimensions"],
                            decoded["fps"], quiet_hold=quiet_hold, write_images=False)
        checks.setdefault("quiet_hold_checks", {})[clip.name] = validated["final_rgb_change"]
    _atomic_write_json(c.root/"reproduction.json", checks)
    passed = checks["same_scene_and_clock"] and contact_error <= 1
    c.write_status(state="complete" if passed else "partial",
                   detail="Eight views and films sealed" if passed else "Replay difference needs review")
    refresh()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "pause", "report", "serve"))
    parser.add_argument("--run-id")
    parser.add_argument("--config", type=Path, default=HERE/"configs/terrain.json")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--foundation-run", default="production-v1")
    parser.add_argument("--landscape-run", default="landscape-v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--through", choices=THROUGH, default="all")
    parser.add_argument("--film-view", choices=VIEWS)
    parser.add_argument("--browser", default=shutil.which("google-chrome"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    cfg = read(args.config)
    if args.smoke:
        cfg.update(stations=9, duration=2)
    c = Campaign(args.cache, args.run_id or ("terrain-smoke-v1" if args.smoke else "terrain-v1"), cfg)
    args.notebook = args.notebook or (c.root/"smoke.ipynb" if args.smoke else NOTEBOOK)
    if args.command == "status":
        print((c.root/"status.json").read_text())
        return
    if args.command == "pause":
        (c.root/"PAUSE").touch()
        return
    if args.command == "report":
        print(publish(c, args.notebook))
        return
    if args.command == "serve":
        package = c.verified("renders", RELEASE)
        if not package:
            parser.error("The Terrain viewer is not sealed")
        handler = partial(SimpleHTTPRequestHandler, directory=package/"site")
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server, suppress(KeyboardInterrupt):
            print(f"http://127.0.0.1:{server.server_port}/{DEFAULT_VIEW}/", flush=True)
            server.serve_forever()
        return
    if shutil.disk_usage(c.top if c.top.exists() else Path.cwd()).free < cfg["disk_gib"]*2**30:
        parser.error("Terrain disk reserve would be exceeded")

    def dependency(name):
        path = c.top/"runs"/name/"config.json"
        if not path.exists():
            parser.error(f"Missing prerequisite campaign {name}; see the run guide")
        return Campaign(c.top, name, read(path))

    base, previous = dependency(args.foundation_run), dependency(args.landscape_run)

    def stop(*_):
        c.stop = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        with c.open(resume=args.resume):
            execute(c, args, base, previous)
            if c.status["state"] == "running":
                c.write_status(state="paused", detail=f"Requested milestone complete: {args.through}")
                publish(c, args.notebook)
    except Pause as exc:
        publish(c, args.notebook)
        print(exc, flush=True)
    except Exception:
        with suppress(Exception):
            publish(c, args.notebook)
        raise


if __name__ == "__main__":
    main()
