"""Run, recover and report Plan 25 Phase 6 without rerunning the films."""

import argparse
from contextlib import suppress
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import time

import numpy as np

from src.artifacts import _atomic_write_json
from src.seeding import derive_component_seed
from .campaign_state import Campaign, DEFAULT_CACHE, Pause, digest, file_hash, read, source_metadata, stamp
from .fisher_geometry.gain import Instrument, geometry_from, tr
from .gain_audit import schedules, validation
from .gain_trial import ARMS, REGIMES, Rule, load_arrays, save_arrays, trial


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE/"plan25_results.ipynb"
STAGES = tuple("6"+letter for letter in ARMS)
SCHEMA = 1
CFG = dict(seed=250606, ticks=420, width=64, m=32, radius=1.35, warm=16,
           pilot=32, dev=16, fresh=64, block=8, budgets=[8, 16, 24, 32, 48, 64],
           active_hours=10., reserve_hours=2/3, game_layouts=32,
           fixed_grid=[.005, .01, .025, .05, .1, .2, .4],
           half_grid=[8, 16, 32, 64], eta_grid=[1e-5, 1e-4, 1e-3, 1e-2])


class Ledger(Campaign):
    def open(self, resume=False):
        if not (self.root/"status.json").exists() and (self.root/"COMPLETED").exists():
            raise ValueError("Completed Phase 6 has a missing ledger")
        return super().open(resume)

    def write_status(self, **fields):
        # The heartbeat is independent of the checkpoint cursor. Charge at most
        # one expected heartbeat interval after an ungraceful loss of the writer.
        if self.status.get("state") == "running" and fields.get("state") == "running":
            from datetime import datetime, timezone
            last = datetime.fromisoformat(self.status["heartbeat"])
            seconds = max(0., (datetime.now(timezone.utc)-last).total_seconds())
            self.prior += min(35., seconds)
        super().write_status(**fields)


def game_checks(base_path, points, layouts):
    import torch
    from .crosswind import Trainer, approach_group, rollout

    base = Trainer.load(base_path).actor

    class Ensemble(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.register_buffer("x", torch.as_tensor(np.repeat(points, len(layouts), axis=0))
                                 .to(next(base.parameters())))

        def forward(self, observations):
            a, b = self.x.unbind(-1)
            group = approach_group(observations)
            level = torch.where(group == 0, a, torch.where(group == 1, b, .9*a*b))
            return self.base(observations) + level[:, None]*observations.new_tensor([-1., 0., 1.])

    flight = rollout(Ensemble(), tuple(layouts)*len(points))
    returns = flight.returns.reshape(len(points), len(layouts))
    crossings = flight.crossings.reshape(len(points), len(layouts), -1)
    return np.column_stack((returns.mean(-1), crossings.mean((-1, -2))))


def sources(root):
    names = ("gain_run.py", "gain_trial.py", "gain_audit.py", "fisher_geometry/gain.py",
             "fisher_geometry/exact.py", "fisher_geometry/tracking.py")
    return {name: file_hash(root/name) for name in names}


class Study:
    def __init__(self, c, args, foundation, anchor_inputs):
        self.c, self.args, self.root, self.cfg = c, args, c.root, c.settings
        self.foundation, self.inputs = foundation, anchor_inputs
        self.instrument = Instrument(geometry_from(foundation/"probes.npz"))
        self.diagnostic = Instrument(geometry_from(foundation/"diagnostic-probes.npz"))
        self.env = {**source_metadata(), "python": sys.version, "numpy": np.__version__,
                    "platform": platform.platform(), "device": "CPU", "dtype": "float64"}
        self.last_report = -np.inf
        self.planned, self.completed = {}, {}
        self.warning = None
        self.stage = "6A"

    def report(self):
        try:
            from .gain_report import publish
            publish(self.root, self.args.notebook)
        except Exception as exc:
            print(f"Notebook refresh deferred: {exc}", file=sys.stderr, flush=True)
        self.last_report = time.monotonic()

    def beat(self, detail=None, *, force=False):
        c = self.c
        if detail:
            c.write_status(stage=self.stage, detail=detail)
        else:
            c.write_status(stage=self.stage)
        _atomic_write_json(self.root/"progress.json", {
            "stage": self.stage, "detail": c.status.get("detail"), "state": c.status["state"],
            "elapsed_seconds": c.wall(), "cap_seconds": 36000,
            "planned": self.planned, "completed": self.completed, "warning": self.warning,
            "last_updated": stamp()})
        if force or time.monotonic() - self.last_report >= 240:
            self.report()
        if c.status["state"] == "running":
            c.check(reserve=self.stage == "6G" or self.args.smoke)

    def do(self, name, fn, inputs=None):
        inputs = {**self.inputs, **(inputs or {})}
        p = self.c.verified("runs", name, inputs)
        if p is None:
            self.beat(f"Running {name}")
            with self.c.unit("runs", name, inputs=inputs, environment=self.env,
                             seeds={"base": self.cfg["seed"]}, progress=False) as p:
                fn(p)
            p = self.c.path("runs", name)
            print(f"Sealed {name}", flush=True)
        return p

    def index(self, source, filename):
        p = self.root/filename
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            if p.samefile(source) or file_hash(p) == file_hash(source):
                return
            raise ValueError(f"Report index collision {p}")
        os.link(source, p)

    def block(self, p, *, rules, panel, regime, reps, m=32, shadow=False,
              collect_marginal=False, marginal=None, detailed=True, evaluate=False):
        params = {"rules": [vars(rule) for rule in rules], "panel": panel, "regime": regime,
                  "reps": list(reps), "m": m, "shadow": shadow, "marginal": collect_marginal,
                  "detail": detailed, "evaluation": evaluate, "config": digest(self.cfg)}
        checkpoint = p/"checkpoint.npz"
        data = trial(self.instrument, self.diagnostic, rules, seed=self.cfg["seed"], panel=panel,
                     regime=regime, replica=list(reps), ticks=self.cfg["ticks"], m=m,
                     width=self.cfg["width"], radius=self.cfg["radius"], warm=self.cfg["warm"],
                     checkpoint=checkpoint, identity=digest(params), beat=self.beat, shadow=shadow,
                     collect_marginal=collect_marginal, marginal=marginal, detailed=detailed)
        if evaluate:
            count = self.cfg["game_layouts"]
            game_seed = derive_component_seed(self.cfg["seed"], "gain/fresh-game")
            layouts = [derive_component_seed(game_seed, str(i)) for i in range(count)]
            ticks = np.unique(np.minimum([0, 52, 157, 210, 420], self.cfg["ticks"]))
            start = time.monotonic()
            values = []
            for k in ticks:
                pts = data["paths"][:, :, k]
                values.append(game_checks(self.foundation/"base.pt", pts.reshape(-1, 2), layouts)
                              .reshape(*pts.shape[:2], 2))
                self.beat()
            data.update(game=np.stack(values, axis=-2), game_ticks=ticks, game_layouts=np.array(layouts),
                        game_seconds=np.array(time.monotonic()-start))
        save_arrays(p/"data.npz", data, compressed=True)
        checkpoint.unlink(missing_ok=True)
        return data

    def execute(self):
        cfg = self.cfg
        m = cfg["m"]
        smoke = self.args.smoke
        initial = self.do("6a-inputs", lambda p: _atomic_write_json(p/"schedules.json",
                          schedules(self.instrument, cfg["radius"])))
        self.index(initial/"schedules.json", "schedules.json")
        profile = self.do("6a-profile", lambda p: self.block(p, rules=[Rule(k, .05) for k in ARMS],
                          panel="profile", regime="line", reps=range(cfg["block"]), m=m, evaluate=True))
        with np.load(profile/"data.npz", allow_pickle=False) as rows:
            elapsed = float(rows["seconds"])
            game = float(rows["game_seconds"])
        self.beat(f"Profile: {elapsed:.1f}s numerical + {game:.1f}s game per paired block", force=True)
        if self.args.through == "6A":
            return
        self.stage = "6B"
        check = self.do("6b-proposal", lambda p: _atomic_write_json(p/"checks.json",
            validation(self.instrument, np.random.default_rng(cfg["seed"]+1), 512 if smoke else 4096)))
        self.index(check/"checks.json", "validation.json")
        self.beat("Validated analytic moments and paired oracle risk", force=True)
        if self.args.through == "6B":
            return

        self.stage = "6C"
        fixed = [Rule("A", p) for p in cfg["fixed_grid"]]

        def screen(name, candidates):
            scores = []
            for regime in REGIMES:
                def run(p):
                    self.block(p, rules=candidates, panel="development", regime=regime,
                               reps=range(cfg["dev"]), m=m, detailed=False)
                data = self.do(f"6c-{name}-{regime}", run, {"rules": digest([vars(i) for i in candidates])})
                with np.load(data/"data.npz") as d:
                    scores.append(d["kl"].mean(axis=(0, 2)))
            return np.mean(scores, axis=0)

        ratings_a = screen("fixed", fixed)
        pi = fixed[int(np.argmin(ratings_a))].fixed
        adaptive = [Rule(k, pi, half=h) for h in cfg["half_grid"] for k in "BD"]
        ratings_bd = screen("ema", adaptive).reshape(-1, 2)
        half = adaptive[2*int(np.argmin(ratings_bd.mean(axis=1)))].half
        kf = [Rule("C", pi, eta=e) for e in cfg["eta_grid"]]
        ratings_c = screen("velocity", kf)
        eta = kf[int(np.argmin(ratings_c))].eta
        rules = [Rule(k, pi, half, eta) for k in ARMS]
        selection = {"fixed_pi": pi, "ema_half_life": half, "kalman_eta": eta,
                     "fixed_scores": dict(zip(map(str, cfg["fixed_grid"]), ratings_a.tolist())),
                     "ema_scores_B_D": dict(zip(map(str, cfg["half_grid"]), ratings_bd.tolist())),
                     "kalman_scores": dict(zip(map(str, cfg["eta_grid"]), ratings_c.tolist())),
                     "replicas_per_regime": cfg["dev"]}
        rule_hash = digest(selection)
        select = self.do("6c-selection", lambda p: _atomic_write_json(p/"selection.json", selection),
                         {"selection": rule_hash})
        self.index(select/"selection.json", "selection.json")
        self.beat(f"Locked pi={pi:g}, EMA half-life={half}, Kalman eta={eta:g}", force=True)
        if self.args.through == "6C":
            return

        self.stage = "6D"
        pilots = []
        for regime in REGIMES:
            def fit_marginal(p):
                self.block(p, rules=rules[:1], panel="development", regime=regime,
                           reps=range(cfg["dev"]), m=m, collect_marginal=True, detailed=False)
            fit = self.do(f"6d-marginal-{regime}", fit_marginal, {"selection": rule_hash})
            with np.load(fit/"data.npz") as d:
                T, rhs = d["moment"].mean(axis=0), d["cross"].mean(axis=0)
            M = self.instrument.g.fisher(np.zeros(2))
            marginal = np.stack(((tr(M, rhs)/tr(M, T))[:, None, None]*np.eye(2),
                                 np.linalg.solve(T, rhs.swapaxes(-1, -2)).swapaxes(-1, -2)), axis=1)
            for lo in range(0, cfg["pilot"], cfg["block"]):
                reps = range(lo, min(lo+cfg["block"], cfg["pilot"]))
                pilots.append(self.do(f"6d-{regime}-{lo:03}", lambda p: self.block(
                    p, rules=rules, panel="pilot", regime=regime, reps=reps, m=m,
                    shadow=True, marginal=marginal), {"selection": rule_hash,
                                                     "marginal": file_hash(fit/"manifest.json")}))

        def aggregate(p):
            parts = [load_arrays(r/"data.npz") for r in pilots]
            ticks = np.concatenate([d["pilot_tick"] for d in parts])
            with np.errstate(invalid="ignore", divide="ignore"):
                valid = np.isfinite(ticks)
                def averaging(start):
                    return np.nansum(ticks[:, :, start:], axis=2)/valid[:, :, start:].sum(axis=2)
                save_arrays(p/"pilot.npz", {"regimes": np.repeat(
                    [str(d["regime"]) for d in parts], [len(d["replica"]) for d in parts]),
                    "metrics": averaging(0), "post_warm_metrics": averaging(cfg["warm"]),
                    "coverage": valid.mean(axis=2), "pilot_tick": ticks,
                    **{key: np.concatenate([d[key] for d in parts]) for key in
                       ("power", "marginal_risk", "clipped_scalar_risk", "window_bias", "raw_ema")}},
                    compressed=True)

        agg = self.do("6d-summary", aggregate, {"pilots": digest([file_hash(p/"manifest.json") for p in pilots])})
        self.index(agg/"pilot.npz", "pilot.npz")
        self.beat("Common-anchor comparisons sealed; preparing different learner histories", force=True)
        if self.args.through == "6D":
            return

        enough = cfg["fresh"]
        budgets = cfg["budgets"]
        estimate = lambda count, grid: (count/cfg["block"])*(
            3*(elapsed+game)+2*(len(grid)-1)*elapsed*4/7)*1.5
        available = 3600*(cfg["active_hours"]-cfg["reserve_hours"])-self.c.wall()
        predicted = estimate(enough, budgets)
        while predicted > available and (len(budgets) > 3 or enough > 32):
            if len(budgets) > 3:
                budgets = [16, 24, m, 48] if 8 in budgets else [24, m, 48]
            else:
                enough -= cfg["block"]
            predicted = estimate(enough, budgets)
        alloc_file = self.root/"allocation.json"
        if alloc_file.exists():
            alloc = read(alloc_file)
            if alloc["selection"] != rule_hash:
                raise ValueError("Fresh allocation has a different development selection")
            enough, budgets = alloc["fresh_per_regime"], alloc["budgets"]
        else:
            _atomic_write_json(alloc_file, {"fresh_per_regime": enough, "budgets": budgets,
                              "estimated_compute_seconds": predicted, "selection": rule_hash})
        self.planned = {"fresh": 3*enough, "budget": 2*enough*(len(budgets)-1)}
        self.completed = {"fresh": 0, "budget": 0}
        if enough != cfg["fresh"] or budgets != cfg["budgets"]:
            self.warning = "Panel reduced before confirmation using measured throughput."
        for phase, bucket, regimes, ms in (("6E", "fresh", REGIMES, [m]),
                                           ("6F", "budget", REGIMES[1:], [b for b in budgets if b != m])):
            self.stage = phase
            for batch_size in ms:
                for regime in regimes:
                    for lo in range(0, enough, cfg["block"]):
                        name = f"{phase.lower()}-{regime}-{batch_size:02}-{lo:03}"
                        reps = range(lo, min(lo+cfg["block"], enough))
                        p = self.do(name, lambda p: self.block(
                            p, rules=rules if phase == "6E" else rules[:4], panel="fresh",
                            regime=regime, reps=reps, m=batch_size, evaluate=phase == "6E",
                            detailed=phase == "6E"), {"selection": rule_hash})
                        self.index(p/"data.npz", f"{bucket}/{name}.npz")
                        self.completed[bucket] += len(reps)
                        self.beat()
            self.beat(f"{phase} paired panel sealed", force=True)
            if self.args.through == phase:
                return

        self.stage = "6G"
        def exhibit(p):
            self.block(p, rules=[rules[1], rules[3]], panel="exhibit", regime="line", reps=[0], m=m)
            with np.load(p/"data.npz") as d:
                paths, gains = d["paths"][0], d["gains"][0]
                save_arrays(p/"exhibit-input.npz", {"teacher": d["teacher"][0], "scalar": paths[0],
                    "matrix": paths[1], "gain_scalar": gains[0], "gain_matrix": gains[1]})
        input_path = self.do("6g-illustration", exhibit, {"selection": rule_hash})
        if not smoke:
            from .gain_exhibit import create_gain_exhibit
            previous = self.c.top/"renders"/"terrain-v1"/"viewer-terrain-v1"/"crosswind-viewer.zip"
            def view(p):
                result = create_gain_exhibit(input_path, p, self.foundation, previous)
                _atomic_write_json(p/"exhibit.json", result)
            release = self.do("6g-viewer", view, {"illustration": file_hash(input_path/"manifest.json"),
                                                  "legacy_gallery": file_hash(previous)})
            self.index(release/"exhibit.json", "exhibit.json")
        self.c.write_status(state="complete", detail="Phase 6 panels and closeout sealed")
        self.beat(force=True)
        _atomic_write_json(self.root/"COMPLETED", {"schema": SCHEMA, "finished": stamp(),
                           "config_hash": digest(cfg), "active_seconds": self.c.wall()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "pause", "report", "serve"))
    parser.add_argument("--run-id")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--foundation-run", default="production-v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--through", choices=STAGES, default="6G")
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    cfg = {**CFG}
    if args.smoke:
        cfg.update(ticks=24, pilot=2, dev=2, fresh=2, block=2, warm=4, game_layouts=2,
                   budgets=[16, 32, 64], fixed_grid=[.025, .1], half_grid=[8, 16], eta_grid=[1e-4, 1e-3])
    c = Ledger(args.cache, args.run_id or ("gain-smoke-v1" if args.smoke else "gain-v1"), cfg)
    args.notebook = args.notebook or (c.root/"smoke.ipynb" if args.smoke else NOTEBOOK)
    if args.command == "status":
        print((c.root/"status.json").read_text())
        return
    if args.command == "pause":
        (c.root/"PAUSE").touch()
        return
    if args.command == "report":
        from .gain_report import publish
        publish(c.root, args.notebook)
        return
    if args.command == "serve":
        release = c.verified("runs", "6g-viewer")
        if not release:
            raise ValueError("The gain gallery is not sealed")
        handler = partial(SimpleHTTPRequestHandler, directory=release/"site")
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server, suppress(KeyboardInterrupt):
            print(f"http://127.0.0.1:{args.port}/directional-adaptation/", flush=True)
            server.serve_forever()
        return
    if (c.root/"COMPLETED").exists():
        print("Phase 6 is already complete; sealed data unchanged")
        return
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    import torch
    torch.set_num_threads(1)
    base = Campaign(args.cache, args.foundation_run, {})
    base.settings = read(base.root/"config.json")
    foundation = base.verified("runs", "foundation")
    if not foundation:
        raise ValueError("Sealed production foundation required")
    identity = {"foundation": file_hash(foundation/"manifest.json"),
                "numeric_sources": digest(sources(HERE)), "schema": SCHEMA,
                "plan": file_hash(HERE/"plan25.md")}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(c, "stop", True))
    try:
        with c.open(args.resume):
            spec = c.root/"identity.json"
            if spec.exists() and read(spec) != identity:
                raise ValueError("Phase 6 run inputs or numerical sources changed; use a new version")
            if not spec.exists():
                _atomic_write_json(spec, identity)
            study = Study(c, args, foundation, identity)
            try:
                study.execute()
                if args.through != "6G":
                    c.write_status(state="paused", detail=f"Stopped at requested {args.through} boundary")
                    study.beat(force=True)
            except Pause as exc:
                c.write_status(state="paused", detail=str(exc))
                study.beat(force=True)
                raise
    except Pause as exc:
        print(str(exc), flush=True)


if __name__ == "__main__":
    main()
