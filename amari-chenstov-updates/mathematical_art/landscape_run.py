"""Independent, resumable Plan 25 Phase 7 campaign."""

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

from src.artifacts import _atomic_write_bytes, _atomic_write_json
from .campaign_state import Campaign, DEFAULT_CACHE, Pause, file_hash, read, source_metadata
from .crosswind import TrainConfig, Trainer, prediction_embedding
from .fisher_geometry.landscape import _points
from .learn import (_actor_vector, _feature_function, _paired_eval, _training_preview,
                    foundation_phase, seeds, train)
from .run import HERE, NOTEBOOK, SCENE_REVISION, VIEWER_KEYS, _format_export, _library


RELEASE = "viewer-landscape-v2"
VIEWS = tuple(f"landscape-{a}-{b}" for a in ("observed", "smoothed")
              for b in ("projection", "metric"))
THROUGH = ("capture", "pilot", "geometry", "scenes", "viewer", "all")


def bank(path, name="probes"):
    with np.load(path / f"{name}.npz") as data:
        return data["states"], data["weights"]


def capture(path, foundation, settings, named, heartbeat):
    inputs = [tuple(torch.from_numpy(x).float() for x in bank(foundation, name))
              for name in ("probes", "diagnostic-probes")]
    config = TrainConfig(episodes_per_batch=settings["episodes"])
    clocks = sorted({0, settings["updates"]//2, settings["updates"]})
    labels = ("gold", "cyan")
    updates = settings["updates"]

    @torch.no_grad()
    def observe(actor):
        return torch.cat([prediction_embedding(actor, *p) for p in inputs]).numpy()

    all_scores, validation, validation_weights = [], {}, {}
    layouts = seeds(named["landscape-eval"], "layout", settings["validation"])
    for name in labels:
        coach, _, scores = train(path, name, lambda: Trainer(config, seed=named[name]), updates,
                                 observe, heartbeat, preserve_weights=True)
        if tuple(coach.actor.state_dict()) != tuple(n for n, _ in coach.actor.named_parameters()):
            raise ValueError("Landscape weight order must match the functional actor")
        with np.load(path / f"{name}-{updates:05d}.npz") as arrays:
            weights, stored = arrays["weights"], arrays["predictions"]
        if not np.array_equal(weights[-1], _actor_vector(coach.actor.state_dict())):
            raise ValueError("Landscape capture endpoint diverged from the accepted actor")
        actor = coach.actor
        error = {}
        for j, ((states, mass), saved) in enumerate(zip(inputs, np.split(stored, 2, axis=-1))):
            feature, _ = _feature_function(actor, states, mass.double()/mass.double().sum())
            replay = _points(feature, weights.astype(float))
            error[f"bank_{j}"] = float(np.max(np.abs(saved-replay)))
            if error[f"bank_{j}"] > 2e-6:
                raise ValueError("Weight capture does not reproduce stored predictions")
        all_scores.append(scores)
        for t in clocks:
            tag = f"{name}-{t:05d}"
            with torch.no_grad():
                torch.nn.utils.vector_to_parameters(torch.from_numpy(weights[t]).clone().to(
                    next(actor.parameters())), actor.parameters())
            validation.update(_paired_eval({tag: actor}, layouts, path))
            heartbeat(f"Recorded held-out flight: {tag}")
        validation_weights[name] = error
    _training_preview(path, all_scores, ["Gold", "Cyan"])
    _atomic_write_json(path / "capture.json", {"updates": updates, "held_out": validation,
        "frozen_updates": clocks, "max_abs_prediction_replay_error": validation_weights,
        "probe_hashes": {n: file_hash(foundation/f"{n}.npz")
                         for n in ("probes", "diagnostic-probes")}})


def report(c, notebook):
    from .landscape_report import publish

    return publish(c, notebook)


def execute(c, args, base):
    cfg = c.settings
    torch.set_num_threads(args.threads)
    environment = {**source_metadata(), "python": sys.version, "numpy": np.__version__,
                   "torch": str(torch.__version__), "cuda": torch.version.cuda, "device": "cpu",
                   "policy_dtype": "float32", "geometry_dtype": "float64", "threads": args.threads}
    last_report = -np.inf

    def refresh():
        nonlocal last_report
        try:
            report(c, args.notebook)
            last_report = time.monotonic()
        except Exception as exc:
            print(f"Notebook refresh failed; continuing: {exc}", file=sys.stderr, flush=True)

    def beat(detail, *, reserve=False):
        c.write_status(detail=detail, peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        if time.monotonic()-last_report > 230:
            refresh()
        c.check(reserve=reserve)

    def do(kind, name, fn, deps=(), *, names=(), extra=None, reserve=False):
        stamp = {str(p.relative_to(c.top)): file_hash(p/"manifest.json") for p in deps}
        stamp.update(extra or {})
        existing = c.verified(kind, name, stamp)
        if existing is not None:
            print(f"Verified {kind}/{name}", flush=True)
            return existing
        c.check(reserve=reserve)
        before = time.monotonic()
        print(f"Starting {kind}/{name}", flush=True)
        with c.unit(kind, name, inputs=stamp, environment=environment,
                    seeds={n: c.seed(n) for n in names}) as path:
            refresh()
            fn(path, {n: c.seed(n) for n in names})
        print(f"Sealed {kind}/{name} in {time.monotonic()-before:.1f} s", flush=True)
        refresh()
        return c.path(kind, name)

    refresh()
    foundation = base.verified("runs", "foundation") if base else None
    if foundation is None:
        foundation = do("runs", "foundation", lambda p, n: foundation_phase(p, cfg, n, beat),
            names=("foundation", "foundation-eval", "probe-main", "probe-check"))
    recorded = do("runs", "capture", lambda p, n: capture(p, foundation, cfg, n, beat),
                  (foundation,), names=("gold", "cyan", "landscape-eval"))
    if args.through == "capture":
        return
    from .landscape_exhibit import (display_audit, measure, pilot, prepare, refine_reconstruction,
                                    render_packet, summarize)
    probe = do("runs", "pilot", lambda p, n: pilot(p, foundation, recorded, cfg, n, beat),
               (foundation, recorded), names=("pilot-frame",))
    if args.through == "pilot":
        return
    surfaces = {}
    for mode in ("observed", "smoothed"):
        prep = do("runs", f"frame-{mode}", lambda p, n: prepare(
            p, foundation, recorded, probe, cfg, mode, n, beat), (foundation, recorded, probe),
            names=(f"{mode}-frame",))
        surfaces[mode] = do("runs", f"strip-{mode}", lambda p, _: measure(
            p, foundation, recorded, prep, cfg, mode, beat), (foundation, recorded, probe, prep))
    audit = do("runs", "audit", lambda p, _: summarize(p, recorded, surfaces, cfg),
               (recorded, *surfaces.values()))
    if args.through == "geometry":
        return
    fold_audit = do("runs", "display-audit", lambda p, _: display_audit(p, surfaces, audit, beat),
                    (*surfaces.values(), audit))
    refined = do("runs", "display-refined", lambda p, _: refine_reconstruction(p, surfaces, audit, beat),
                 (*surfaces.values(), audit, fold_audit))
    packets = {}
    for key in VIEWS:
        metric_variant = key.endswith("-metric")
        packets[key] = do("scenes", key + ("-v2" if metric_variant else ""), lambda p, _: _atomic_write_json(
            p/"scene.json", render_packet(key, c.run_id, environment, foundation, recorded,
                                          surfaces, audit, cfg, refined)),
            (foundation, recorded, *surfaces.values(), audit) + ((refined,) if metric_variant else ()))
    if args.through == "scenes":
        return
    originals = ({key: base.verified("scenes", key + SCENE_REVISION) for key in VIEWER_KEYS}
                 if base and not args.smoke else {})
    originals = {key: val for key, val in originals.items() if val is not None}
    viewer_settings = base.settings if originals else cfg
    bundle = do("renders", RELEASE, lambda p, _: _library(p, {**originals, **packets}, viewer_settings),
                (*originals.values(), *packets.values()), reserve=True)
    def inspect_bundle(path, _):
        command = [sys.executable, "-m", "mathematical_art.rendering.check_bundle",
                   str(bundle/"crosswind-viewer.zip"), "--landscape", "--output", str(path/"stills")]
        if args.browser:
            command += ["--browser", args.browser]
        if len(originals) == len(VIEWER_KEYS):
            command += ["--originals"]
        with (path/"browser.log").open("ab") as logs:
            process = subprocess.Popen(command, stdout=logs, stderr=logs, start_new_session=True)
            try:
                while process.poll() is None:
                    beat("Checking standalone viewer on desktop and phone", reserve=True)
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
                raise RuntimeError(f"Offline viewer validation failed; see {path/'browser.log'}")
        _atomic_write_json(path/"viewer-check.json", {"desktop": [1280, 1000], "phone": [390, 844],
                           "views": list(packets), "originals": list(originals)})
    do("renders", "viewer-check-v2", inspect_bundle, (bundle,), reserve=True)
    if args.through == "viewer":
        return
    recommended = read(audit/"summary.json")["preferred"]
    preferred = args.film_view or (recommended if "observed" in recommended else
                                  "landscape-smoothed-projection")
    film = packets[preferred]
    default_width = 360 if args.smoke else 720
    def movie(name, source, width, camera):
        return do("renders", name, lambda p, _: _format_export(c, p, source/"scene.json",
            width, camera, args.browser, lambda _: beat(f"Exporting {name}", reserve=True)), (source,),
            extra={"width": width, "camera": camera}, reserve=True)
    public = movie("the-landscape", film, default_width, "cinematic")
    if not args.smoke:
        movie("master-landscape", film, 1080, "cinematic")
        comparison = (packets["landscape-smoothed-projection"] if preferred.endswith("metric") else
                      packets["landscape-smoothed-metric"])
        movie("study-landscape", comparison, default_width, "fixed")
    replica = movie("replay-landscape", film, default_width, "cinematic")
    from PIL import Image
    with Image.open(public/"contact.png") as a, Image.open(replica/"contact.png") as b:
        error = float(np.mean(np.abs(np.asarray(a).astype(float)-np.asarray(b).astype(float))))
    first, second = (read(p/"capture.json") for p in (public, replica))
    same = all(first[k] == second[k] for k in ("scene_sha256", "sampled_frames", "camera"))
    _atomic_write_json(c.root/"reproduction.json", {"same_scene_and_clock": same,
        "mean_absolute_contact_sheet_rgb": error, "bit_identical": file_hash(public/"film.mp4") ==
        file_hash(replica/"film.mp4")})
    c.write_status(state="complete" if same and error <= 1 else "partial",
                   detail="Four views and film exports sealed" if same and error <= 1 else
                   "Exports sealed; replay difference needs review")
    refresh()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "pause", "report", "serve"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--foundation-run", default="production-v1")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--config", type=Path, default=HERE/"configs/landscape.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--notebook", type=Path, default=None)
    parser.add_argument("--through", choices=THROUGH, default="all")
    parser.add_argument("--browser", default=shutil.which("google-chrome"))
    parser.add_argument("--film-view", choices=VIEWS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    cfg = read(args.config)
    if args.smoke:
        cfg.update(updates=12, episodes=3, validation=8, probe_count=36, rank=6,
                   anchor_stride=3, stations=5, smoothing=[1, 2], duration=2)
    c = Campaign(args.cache, args.run_id or ("landscape-smoke-v1" if args.smoke else "landscape-v1"), cfg)
    args.notebook = args.notebook or (c.root/"smoke.ipynb" if args.smoke else NOTEBOOK)
    if args.command == "status":
        print((c.root/"status.json").read_text())
        return
    if args.command == "pause":
        (c.root/"PAUSE").touch()
        return
    if args.command == "report":
        print(report(c, args.notebook))
        return
    if args.command == "serve":
        package = c.verified("renders", RELEASE)
        if package is None:
            parser.error("Landscape viewer not sealed")
        with ThreadingHTTPServer(("127.0.0.1", args.port), partial(
                SimpleHTTPRequestHandler, directory=package/"site")) as server, suppress(KeyboardInterrupt):
            print(f"http://127.0.0.1:{server.server_port}/landscape-observed-projection/", flush=True)
            server.serve_forever()
        return
    base_config = c.top/"runs"/args.foundation_run/"config.json"
    base = Campaign(c.top, args.foundation_run, read(base_config)) if base_config.is_file() and not args.smoke else None
    if shutil.disk_usage(c.top if c.top.exists() else Path.cwd()).free < cfg["disk_gib"]*2**30:
        parser.error("Free space below Landscape working reserve")

    def stop(*_):
        c.stop = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        with c.open(resume=args.resume):
            execute(c, args, base)
            if c.status["state"] == "running":
                c.write_status(state="paused", detail=f"Requested milestone complete: {args.through}")
                report(c, args.notebook)
    except Pause as exc:
        report(c, args.notebook)
        print(exc, flush=True)
    except Exception:
        with suppress(Exception):
            report(c, args.notebook)
        raise


if __name__ == "__main__":
    main()
