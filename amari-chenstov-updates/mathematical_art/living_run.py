"""Execute and resume Plan 25 Phase 9, without opening prior campaigns for writes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from copy import copy
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
from threading import RLock
import time

import numpy as np
import torch

from src.artifacts import _atomic_write_json
from .campaign_state import Campaign, DEFAULT_CACHE, Pause, file_hash, read, source_metadata
from .learn import _write_arrays
from .living_exhibit import diagonal_stats, qualify, reference_errors
from .living_report import publish
from .living_viewer import BASE_RELEASE as RELEASE, SURFACE_RELEASE, WIDE_RELEASE, package_surface_viewer
from .terrain_exhibit import PERIODS, verify_capture


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE/"plan25_results.ipynb"
MILESTONES = ("inputs", "profile", "acquisition", "reference", "geometry", "scenes", "all")
RULES = {"coarse": (8, 1., 258109), "medium": (16, 1., 258109),
         "fine": (16, .5, 258109), "repeat": (16, .5, 258221)}
REFINED = {"coarse": (32, .5, 258109), "medium": (64, 1., 258109),
           "fine": (64, .5, 258109), "repeat": (64, .5, 258221)}
MANIFEST_SEEDS = {role: list(rule) for role, rule in RULES.items()}


class Ledger(Campaign):
    def write_status(self, **fields):
        if fields.get("state") == self.status.get("state") == "running":
            last = datetime.fromisoformat(self.status["heartbeat"])
            self.prior += min(60., max(0., (datetime.now(timezone.utc)-last).total_seconds()))
        super().write_status(**fields)


def cfg_for(args):
    return {"schema": 1, "active_hours": 5., "reserve_hours": 1/3, "threads": args.threads,
            "duration": 20 if not args.smoke else 2, "smoke": args.smoke, "stops": 16,
            "source_runs": [args.foundation_run, args.landscape_run, args.terrain_run, args.gain_run]}


def sealed_campaign(cache, name):
    c = Campaign(cache, name, {})
    c.settings = read(c.root/"config.json")
    return c


class Study:
    def __init__(self, c, args):
        self.c, self.args = c, args
        f, l, t, g = (sealed_campaign(c.top, n) for n in c.settings["source_runs"])
        self.foundation = f.verified("runs", "foundation")
        self.capture = l.verified("runs", "capture")
        self.terrain = t
        self.base_viewer = g.verified("runs", "6g-viewer")/"gallery"/"crosswind-viewer.zip"
        self.banks = tuple(self.foundation/(n+".npz") for n in ("probes", "diagnostic-probes"))
        self.fits = {k: t.verified("runs", "fit-"+k) for k in PERIODS}
        self.displays = {k: t.verified("runs", "display-"+k) for k in PERIODS}
        self.original = {(p, d): t.verified("runs", f"patch-{p}-{d}")
                         for p in PERIODS for d in ("affine", "quadratic")}
        self.env = {**source_metadata(), "python": sys.version, "torch": str(torch.__version__),
                    "numpy": np.__version__, "device": "cpu", "threads": args.threads,
                    "scientific_precision": "float64"}
        self.stage, self.job = "9A", "reference"
        self.lock, self.activity, self.publish_time = RLock(), {}, [-np.inf]

    def report(self):
        with self.lock:
            try:
                publish(self.c, self.args.notebook)
            except Exception as exc:
                print(f"Notebook refresh deferred: {exc}", file=sys.stderr, flush=True)
            self.publish_time[0] = time.monotonic()

    def beat(self, detail=None):
        c = self.c
        with self.lock:
            if detail:
                self.activity[self.job] = (self.stage, detail)
            fields = {"stage": " + ".join(dict.fromkeys(p for p, _ in self.activity.values())) or self.stage,
                      "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
            if self.activity:
                fields["detail"] = " / ".join(f"{phase}: {note}" for phase, note in self.activity.values())
            c.write_status(**fields)
            if time.monotonic()-self.publish_time[0] > 235:
                self.report()
            if c.status["state"] == "running":
                c.check(reserve=self.stage == "9E")

    def do(self, name, run, deps=(), *, kind="runs", extra=None, code=()):
        c = self.c
        inputs = self.dependencies(deps, extra, code)
        path = c.verified(kind, name, inputs)
        if path is not None:
            return path
        started = time.monotonic()
        print(f"Starting {name}", flush=True)
        self.beat(f"Working on {name}")
        with c.unit(kind, name, inputs=inputs, environment=self.env, seeds=MANIFEST_SEEDS,
                    progress=False) as path:
            run(path)
        print(f"Sealed {name} ({time.monotonic()-started:.1f}s)", flush=True)
        self.report()
        return c.path(kind, name)

    def dependencies(self, deps, extra, code):
        c = self.c
        inputs = {str(p.relative_to(c.top)): file_hash(p/"manifest.json") for p in deps}
        inputs.update({str(path.relative_to(HERE)): file_hash(path) for path in
                       (HERE/source for source in code)})
        inputs.update(extra or {})
        return inputs

    def workers(self, jobs, limit=4):
        """Only this process seals units and writes the shared ledger."""
        c = self.c
        todo, done, live = [], {}, {}
        for job in jobs:
            name, function, opts, deps, extra, code = job
            inputs = self.dependencies(deps, extra, (*code, "living_worker.py"))
            old = c.verified("runs", name, inputs)
            if old is not None:
                done[name] = old
            else:
                todo.append((name, function, opts, inputs))
        total = len(jobs)
        try:
            while todo or live:
                while todo and len(live) < limit:
                    name, function, opts, inputs = todo.pop(0)
                    manager = c.unit("runs", name, inputs=inputs, environment=self.env,
                                     seeds=MANIFEST_SEEDS, progress=False)
                    path = manager.__enter__()
                    try:
                        log = path/"worker.log"
                        config = path/"worker.json"
                        values = {"path": path, **opts}
                        resolved = {k: os.fspath(v) if isinstance(v, Path) else
                                    [os.fspath(x) for x in v] if k == "banks" else v
                                    for k, v in values.items()}
                        _atomic_write_json(config, {"function": function, "payload": resolved,
                                           "path_keys": [k for k, v in values.items() if isinstance(v, Path)],
                                           "threads": self.args.threads})
                        with log.open("ab") as out:
                            child = subprocess.Popen([sys.executable, "-m", "mathematical_art.living_worker",
                                                      str(config)], stdin=subprocess.DEVNULL,
                                                     stdout=out, stderr=subprocess.STDOUT)
                    except BaseException:
                        manager.__exit__(*sys.exc_info())
                        raise
                    live[name] = manager, child, log
                    print(f"Started {name}", flush=True)
                for name, (manager, child, log) in list(live.items()):
                    val = child.poll()
                    if val is not None:
                        del live[name]
                        if val != 0:
                            exc = RuntimeError(f"{name} exited {val}; see {log}")
                            manager.__exit__(type(exc), exc, None)
                            raise exc
                        manager.__exit__(None, None, None)
                        done[name] = c.path("runs", name)
                        print(f"Sealed {name}", flush=True)
                if live:
                    progress = []
                    for name, (_, _, log) in live.items():
                        with log.open("rb") as f:
                            f.seek(max(0, log.stat().st_size-320))
                            lines = f.read().decode(errors="replace").splitlines()
                        progress.append(f"{name}: {lines[-1] if lines else 'starting'}")
                    self.beat(f"{len(done)}/{total} sealed. " + " | ".join(progress))
                    time.sleep(2)
            self.report()
        except BaseException:
            exc = sys.exc_info()
            for _, child, _ in live.values():
                with suppress(ProcessLookupError):
                    child.terminate()
            for manager, child, _ in live.values():
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                manager.__exit__(*exc)
            raise
        return done

    def inputs(self):
        def measure(p):
            verify_capture(p, self.capture, self.foundation)
            x = {}
            patch = self.original["acquisition", "quadratic"]/"patch.npz"
            view = self.displays["acquisition"]/"quadratic.npz"
            with np.load(patch) as k, np.load(view) as v:
                s = k["support"]
                mask = s[1:, :-1] & s[1:, 1:] & s[:-1, :-1] & s[:-1, 1:]
                for name, expected in (("projection", [.145264, .616964]), ("metric", [.010599, .065037])):
                    x[name], _, _ = diagonal_stats(v[name], k["length_other"], mask,
                                                   k["cell_mask"] & v[name+"_cells"])
                    if x[name]["valid"] != 704:
                        raise ValueError("Acquisition support audit did not recover 704 cells")
                    np.testing.assert_allclose([x[name]["median"], x[name]["p95"]], expected, atol=1e-6)
            baseline = read(self.fits["acquisition"]/"blocked.json")["summary"]["quadratic"]["film"]
            np.testing.assert_allclose(baseline["relative_to_training_mean"], .9181, atol=1e-4)
            _atomic_write_json(p/"baseline.json", {**x, "reconstruction": baseline})
        return self.do("9a-inputs", measure, (self.foundation, self.capture, *self.original.values(),
                                              *self.displays.values(), *self.fits.values()))

    def flows(self, through, identity):
        from .living_flow import run_flow
        code = ("living_flow.py", "crosswind/training.py", "crosswind/rollout.py", "crosswind/game.py")
        initial = self.capture/"gold-00000.pt"
        cfg = self.c.settings
        small = 8 if cfg["smoke"] else 20

        def probe(path):
            start = time.monotonic()
            J, h = 4, .5
            run_flow(path, initial, self.banks, updates=small, J=J, h=h, seed=258109, beat=self.beat)
            per = (time.monotonic()-start)/small
            _atomic_write_json(path/"profile.json", {"seconds_per_tick": per, "J": J, "h": h,
                              "full_reference_minutes": per*1000*(4+8+16+16)/8/60})
        profile = self.do("9a-profile", probe, (identity,), code=code)
        if through == "profile":
            return {}
        audit = read(profile/"profile.json")
        self.stage = "9B"

        def job(role, ticks, prefix=None, *, refined=False):
            J, h, seed = (REFINED if refined else RULES)[role]
            if cfg["smoke"]:
                J = {"coarse": 1, "medium": 2, "fine": 2, "repeat": 2}[role]
            settings = {"J": J, "h": h, "seed": seed, "updates": ticks}
            return (f"9b-{'refined-' if refined else ''}{role}-{ticks:04}", "flow",
                    {"initial": initial, "banks": self.banks, **settings, "prefix": prefix},
                    (identity, *((prefix,) if prefix else ())), settings, code)

        def produce(ticks, prefixes=None, *, refined=False):
            tasks = {role: job(role, ticks, (prefixes or {}).get(role), refined=refined)
                     for role in RULES}
            paths = self.workers(tasks.values())
            return {role: paths[task[0]] for role, task in tasks.items()}

        def assess(period, paths, expected, *, refined=False):
            def summary(p):
                with np.load(self.capture/"gold-01000.npz", allow_pickle=False) as z:
                    all_banks = z["predictions"][:expected+1]
                with np.load(self.banks[0], allow_pickle=False) as bank:
                    width = len(bank["weights"])*3
                gold, diagnostic = all_banks[:, :width], all_banks[:, width:]
                decoded = {}
                for role, path in paths.items():
                    with np.load(path/"flow.npz", allow_pickle=False) as a:
                        decoded[role] = (a["predictions"], a["diagnostic_predictions"])
                for x, y in decoded.values():
                    np.testing.assert_allclose(x[0], gold[0], atol=2e-6)
                    np.testing.assert_allclose(y[0], diagnostic[0], atol=2e-6)
                outcome = qualify(gold, diagnostic, decoded, expected_ticks=expected)
                if refined:
                    # Change batch count alone at h=.5, and step size alone at J=64.
                    outcome["checks"]["batch"] = {
                        bank: reference_errors(target, decoded["coarse"][i], decoded["fine"][i])
                        for i, (bank, target) in enumerate((("film", gold), ("diagnostic", diagnostic)))}
                    valid = all(d["relative"]["rms"] is not None and d["updates"] == expected
                                and d["relative"]["rms"] < .05 and d["relative"]["p95"] < .10
                                for check in outcome["checks"].values() for d in check.values())
                    outcome.update(qualified=valid, label=("Estimated fluid flow" if valid else
                                   "Estimated mean-dynamics reference"))
                mode = next(k for k in ("fine", "medium", "coarse") if k in decoded)
                vals, diag = decoded[mode]
                _write_arrays(p/"selected.npz", predictions=vals, diagnostic_predictions=diag)
                flow = read(paths[mode]/"flow.json")
                _atomic_write_json(p/"reference.json", {**outcome, "J": flow["J"], "h": flow["h"],
                                   "stop": len(vals)-1, "samples": flow["episodes"],
                                   "source": paths[mode].name, "refined_batches": refined})
            return self.do(f"9b-{period}"+("-refined" if refined else ""), summary, (identity, *paths.values()),
                           code=("living_exhibit.py",), extra={"expected": expected})

        clipped = 12 if cfg["smoke"] else 200
        paths = produce(clipped)
        acquisition = assess("acquisition", paths, clipped)
        out = {"acquisition": acquisition}
        if through == "acquisition":
            return out
        if cfg["smoke"]:
            return out
        needs_more = not read(acquisition/"reference.json")["qualified"]
        refined = needs_more and self.c.wall()+audit["full_reference_minutes"]*60*4 < (5-1.25)*3600
        if refined:
            self.beat("Refining acquisition: Monte Carlo batch count did not qualify at J=16")
            paths = produce(clipped, refined=True)
            acquisition = assess("acquisition", paths, clipped, refined=True)
            out["acquisition"] = acquisition
        per_test = max(read(p/"flow.json")["seconds"] for p in paths.values())/clipped
        # Reserve time for the visual exhibit even if a larger run would fit the nominal cap.
        finish_seconds = 1.25*800*per_test
        complete_ok = self.c.wall()+finish_seconds < (5-1.25)*3600
        allocation = self.do("9b-allocation-refined" if refined else "9b-allocation",
            lambda p: _atomic_write_json(p/"allocation.json", {
            "extend": complete_ok, "estimated_remaining_flow_seconds": finish_seconds,
            "acquisition_checks": read(acquisition/"reference.json")["qualified"]}), (acquisition,))
        if read(allocation/"allocation.json")["extend"]:
            complete = produce(1000, paths, refined=refined)
            out["complete"] = assess("complete", complete, 1000, refined=refined)
        else:
            self.beat("Using the acquisition prefix in Complete to protect publication time")
        return out

    def execute(self):
        stop = self.args.through
        identity = self.inputs()
        if stop == "inputs":
            return
        if stop in ("profile", "acquisition", "reference"):
            self.flows(stop, identity)
            return
        from .living_pipeline import finish, geometry
        if stop == "geometry":
            geometry(self, identity)
            return
        side = copy(self)
        side.job = "terrain"
        with ThreadPoolExecutor(max_workers=1) as executor:
            def prepare():
                try:
                    return geometry(side, identity)
                finally:
                    with self.lock:
                        self.activity.pop(side.job, None)
            terrain = executor.submit(prepare)
            try:
                refs = self.flows(stop, identity)
            except BaseException:
                self.c.stop = True
                raise
            with self.lock:
                self.activity.pop(self.job, None)
            surfaces = terrain.result()
        self.job = "publication"
        finish(self, identity, refs, surfaces)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("start", "status", "pause", "report", "serve", "package-viewer"))
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--run-id")
    p.add_argument("--notebook", type=Path)
    p.add_argument("--foundation-run", default="production-v1")
    p.add_argument("--landscape-run", default="landscape-v1")
    p.add_argument("--terrain-run", default="terrain-v1")
    p.add_argument("--gain-run", default="gain-v1")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--through", choices=MILESTONES, default="all")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--browser", default=shutil.which("google-chrome"))
    args = p.parse_args()
    c = Ledger(args.cache, args.run_id or ("living-smoke-v1" if args.smoke else "living-v1"), cfg_for(args))
    args.notebook = args.notebook or (c.root/"smoke.ipynb" if args.smoke else NOTEBOOK)
    if args.command == "status":
        print((c.root/"status.json").read_text())
        return
    if args.command == "pause":
        if not (c.root/"COMPLETED").exists():
            (c.root/"PAUSE").touch()
        return
    if args.command == "report":
        print(publish(c, args.notebook))
        return
    if args.command == "package-viewer":
        print(package_surface_viewer(c)/"crosswind-viewer.zip")
        return
    if args.command == "serve":
        release = (c.verified("renders", SURFACE_RELEASE) or c.verified("renders", WIDE_RELEASE)
                   or c.verified("renders", RELEASE))
        if not release:
            raise ValueError("No sealed Living Terrain gallery")
        app = partial(SimpleHTTPRequestHandler, directory=release/"site")
        with ThreadingHTTPServer(("127.0.0.1", args.port), app) as s, suppress(KeyboardInterrupt):
            print(f"http://127.0.0.1:{s.server_port}/living-terrain/", flush=True)
            s.serve_forever()
        return
    if (c.root/"COMPLETED").exists():
        print("Phase 9 is already sealed")
        return
    torch.set_num_threads(args.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(args.threads)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(c, "stop", True))
    try:
        with c.open(resume=args.resume):
            study = Study(c, args)
            study.execute()
            if c.status["state"] == "running":
                c.write_status(state="paused", detail=f"Requested milestone complete: {args.through}")
            study.report()
    except Pause as exc:
        publish(c, args.notebook)
        print(exc, flush=True)
    except Exception:
        with suppress(Exception):
            publish(c, args.notebook)
        raise


if __name__ == "__main__":
    main()
