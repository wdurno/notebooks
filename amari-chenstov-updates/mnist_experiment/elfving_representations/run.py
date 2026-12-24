"""Resumable calibration and fresh paired assessment for Plan 21."""

import argparse
import base64
from collections import defaultdict
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import mean
import time
import traceback

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory.control import ResourceLimit, StopRequested, utc_now
from mnist_experiment.fisher_memory.learner import StopRequested as LearnerStop
from mnist_experiment.fisher_memory_grid_registration.data import MNISTSource
from mnist_experiment.fisher_memory_regression.config import content_hash
from mnist_experiment.fisher_memory_regression.runtime import (
    RuntimeBudget, dataset_manifest, file_bytes, provenance, read_json, setup_torch,
)

from . import ALLOCATION_FAMILY, PROTOCOL
from .config import ARMS, CAP, CLOSE_RESERVE, DATA, FAMILY, NOTEBOOK, RATIOS, REPO, ROOT, configuration, recipe
from .runtime import charge, peer_seconds, sources, writer_lock


def render_snapshot(path, snapshot):
    from .report import render
    pilot = dict(snapshot.get("pilot") or {})
    if "example_png_base64" in pilot:
        pilot["example_png"] = base64.b64decode(pilot.pop("example_png_base64"), validate=True)
    return render(path, **{**snapshot, "pilot": pilot})


def paired_example(data):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import torch

    fig = Figure(figsize=(5.5, 4.), layout="constrained")
    canvas = FigureCanvasAgg(fig)
    grids = data["matched_bank"].corners(data["pretrain_x"], torch.tensor([0]))[0]
    for i, (ax, grid) in enumerate(zip(fig.subplots(2, 2).flat, grids, strict=True)):
        ax.imshow(grid[1], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Motion {1+i//2}, handwriting {1+i%2}", fontsize=10)
        ax.set_axis_off()
    fig.suptitle("One training rectangle (query images)")
    stream = BytesIO()
    canvas.print_png(stream)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def old_stats(row):
    rms = [math.sqrt(m["base_mse"]) for m in row["metrics"]]
    return (mean(rms[1:]) - rms[0], rms[-1] - rms[0]), (mean(rms[1:]), rms[-1])


def calibration_score(rows, parents):
    gaps, old, risk, safeguard = [], [], [], []
    for row in rows:
        parent = parents[row["replica"]]
        if (parent["plan_hash"] != row["plan_hash"] or parent["N"] != row["N"]
                or [x["observations"] for x in parent["metrics"]]
                != [x["observations"] for x in row["metrics"]]):
            raise ValueError("unpaired calibration trajectories")
        a, absolute = old_stats(row)
        b, ref = old_stats(parent)
        gaps.append(tuple(x-y for x, y in zip(a, b, strict=True)))
        old.append(tuple(x-y for x, y in zip(absolute, ref, strict=True)))
        safeguard.extend(a)
        risk.append(mean(m["novel_mse"] for m in row["metrics"][1:]))
    matched = [mean(series) for series in zip(*gaps, strict=True)]
    return dict(arm=rows[0]["arm"], strength=rows[0]["strength"], risk=mean(risk),
                horizon=rows[0]["N"], retention_gap=matched,
                absolute_old_gap=[mean(series) for series in zip(*old, strict=True)],
                violation=max(0., *(abs(x)-.10 for x in matched), *(x-.50 for x in safeguard)),
                init_seconds=mean(r["init_seconds"] for r in rows), pairs=len(rows))


def verify_pairing(rows, store):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["replica"]].append(row)
    for items in grouped.values():
        signature = None
        assets = set()
        for row in items:
            unit = store.unit_path(row["unit_id"])
            fits = read_json(unit / "fits.json")
            # The stream and named seeds are common; fitted archives are not.
            value = (row["plan_hash"], row["summary"]["recipe"],
                     [(f["step"], f["n"], f["observations"], f["selected_replay_ids"],
                       f.get("seed")) for f in fits])
            if (signature is not None and signature != value) or row["asset_id"] in assets:
                raise ValueError("fresh block is unpaired or reuses a fitted initialization")
            signature = value
            assets.add(row["asset_id"])
            retired = read_json(unit / "retirement.json")["retirements"]
            ids = [r["exposure"] for r in retired]
            total = row["metrics"][-1]["observations"]
            if ids != list(range(max(0, total - row["summary"]["capacity"]))):
                raise ValueError("repeated or missing FIFO retirement")


class Study:
    def __init__(self, args, cfg, store, budget):
        from .runner import Runner, record

        self.args, self.cfg, self.store, self.budget = args, cfg, store, budget
        self.runner = Runner(cfg, store, MNISTSource(args.data_root), budget,
                             on_progress=self.progress, stop_at=args.smoke_stop_at)
        self.records = [record(store, e["unit_id"]) for e in store.iter_units(completed_only=True)
                        if e["metadata"].get("kind") == "grid_registration_trajectory"]
        self.stage, self.state, self.current, self.reason = "1: resource pilot", "running", None, None
        self.n, self.last_report, self.last_status = 0, -math.inf, -math.inf
        self.new_paths = 0
        self.warnings = []

    def decision(self, name):
        unit = f"decision-{name}"
        if self.store.is_complete(unit):
            return read_json(self.store.unit_path(unit) / "result.json")
        return None

    def seal(self, name, value):
        prior = self.decision(name)
        if prior is not None:
            if prior != value:
                raise ValueError(f"sealed decision differs: {name}")
            return prior
        unit = f"decision-{name}"
        self.store.begin(unit, dict(kind="elfving_decision", name=name, schema=1))
        self.store.write_json(unit, "result.json", value)
        self.store.complete(unit)
        return value

    def progress(self, force=False, finalizing=False, novel_count=None, **_):
        if not finalizing:
            self.budget.check()
        if novel_count is not None:
            self.n = novel_count
        now = time.monotonic()
        if not force and now - self.last_status < 20:
            return
        self.last_status = now
        pilot = self.decision("pilot")
        alloc = self.decision("allocation")
        survey = self.decision("selection")
        target = alloc["replicas"] if alloc else 1 if self.args.smoke else 8
        fresh = [r for r in self.records if r["partition"] == "confirmation"]
        done = {(r["replica"], r["arm"]) for r in fresh}
        complete = sum(all((i, a) in done for a in ARMS) for i in range(target))
        remaining = None
        if alloc:
            remaining = sum(alloc["arm_seconds"][a] for i in range(target) for a in ARMS
                            if (i, a) not in done) / 3600
        elif pilot:
            measured_development = [r for r in self.records if r["partition"] == "development"]
            remaining = max(0., pilot["forecast_hours"] -
                            sum(r["summary"]["active_seconds"] + r["laboratory_init_seconds"] for r in measured_development
                                if not any(s["summary"]["parent"] == r["unit_id"]
                                           for s in measured_development)) / 3600)
        status = dict(status=self.state, stage=self.stage, current=self.current, novel_count=self.n,
                      charged_hours=self.budget.used / 3600, remaining_hours=self.budget.remaining / 3600,
                      forecast_hours=remaining, complete_paths=len(fresh), planned_paths=target*len(ARMS),
                      complete_fresh_blocks=complete, planned_fresh_blocks=target,
                      completed_paths=len(self.records), heartbeat=utc_now(), warnings=self.warnings,
                      completed_units=len(self.records),
                      planned_units=(17 if self.args.smoke else 55) + len(ARMS)*target,
                      partial=self.state != "completed",
                      reason=self.reason, pid=os.getpid(), root=str(self.store.root))
        self.store.write_json(None, "status.json", status, finalizing=True)
        if not force and now - self.last_report < 900:
            return
        self.last_report = now
        rows = [r for r in self.records if r["partition"] in ("development", "confirmation")]
        development = dict(survey or {})
        if final_dev := self.decision("development-full"):
            development["full"] = final_dev["rows"]
        snapshot = dict(status=status, records=rows, development=development, pilot=pilot)
        self.store.write_json(None, "report_snapshot.json", snapshot, finalizing=True)
        try:
            render_snapshot(self.args.notebook, snapshot)
        except Exception as exc:
            traceback.print_exc()
            msg = f"Notebook render failed; use status or --stage report: {exc}"
            if msg not in self.warnings:
                self.warnings.append(msg)
                self.store.write_json(None, "status.json", status, finalizing=True)

    def job(self, arm, strength, partition, replica, target, *, epsilon=1e-6, cadence=1,
            parent=None, pilot=None, measure_ratios=False):
        family = pilot or partition
        prior = next((r for r in self.records if r["arm"] == arm and r["strength"] == strength
                      and r["replica"] == replica and r["N"] == target and r["epsilon"] == epsilon
                      and r["cadence"] == cadence and r["summary"]["family"] == family+"--grid"), None)
        if prior is not None:
            return prior
        if not self.args.smoke and self.budget.remaining <= CLOSE_RESERVE:
            raise ResourceLimit("protecting the closing reserve")
        self.current = f"{family}/{replica}/{arm}/{strength:.6g}/n{target}"
        self.n = parent or 0
        self.progress(force=True)
        row = self.runner.run_arm(arm, strength, epsilon, cadence,
                                  "development" if pilot else partition, replica, target,
                                  parent_target=parent, family=family, measure_ratios=measure_ratios)
        if not row["valid"]:
            raise ValueError("cannot use trajectory with invalid predictive metrics")
        self.records.append(row)
        self.new_paths += 1
        print(json.dumps(dict(event="path_completed", unit=row["unit_id"],
                             seconds=row["summary"]["active_seconds"], init_seconds=row["init_seconds"],
                             risk=row["summary"]["novel_auc"])), flush=True)
        self.progress(force=True)
        if self.args.max_paths and self.new_paths >= self.args.max_paths:
            raise StopRequested("requested invocation path limit")
        return row

    def pilot(self):
        if existing := self.decision("pilot"):
            return existing
        N, short = self.cfg.novel_count, self.cfg.screen_novel_count
        start = self.job("A", 0., "pilot", 0, N, pilot="pilot-baseline", measure_ratios=True)
        health = read_json(self.store.unit_path(start["asset_id"]) / "health.json")
        numerical = health["pilot"]
        if numerical["recommended_epsilon"] is None:
            raise ValueError("pilot did not find reliable damping; inspect initialization health")
        epsilon = float(numerical["recommended_epsilon"])
        scales = numerical["by_epsilon"][f"{epsilon:g}"]["gradient_ratios"]
        if any(scales[a] is None or not math.isfinite(scales[a]) or scales[a] <= 0 for a in "BCDEF"):
            raise ValueError("unresolved pilot gradient scale; inspect initialization health")
        raw_scales = scales
        scales = dict(raw_scales, G=raw_scales["F"])
        multipliers = (.1,) if self.args.smoke else RATIOS
        grid = {a: [float(x/scales[a]) for x in multipliers] for a in ARMS[1:]}
        with self.runner.treatment("A", 0., 1e-6, 1, measure_ratios=True):
            _, _, data, _, _ = self.runner.assets("pilot-baseline--grid", 0, "development")
            example = paired_example(data)
        # Measure both expensive auxiliaries at the full training schedule
        # but use a short online horizon for the resource check.
        n_time = min(5, short)
        sample = [self.job(a, grid[a][0], "pilot", 0, n_time, epsilon=epsilon,
                           pilot="pilot-cost") for a in "FG"]
        per_init = max(r["laboratory_init_seconds"] for r in sample)
        per_path = 1.15 * start["summary"]["active_seconds"]
        ndev, target = (1, 1) if self.args.smoke else (2, 8)
        fraction = (start["metrics"][short]["learning_seconds"] /
                    start["metrics"][-1]["learning_seconds"])
        dev_inits = ndev * (1 + 6 * len(multipliers))
        def expected(cadence):
            base = start["laboratory_init_seconds"]
            init = base + max(0., per_init - base)/cadence
            dev = (dev_inits * fraction + ndev * len(ARMS) * (1-fraction)) * per_path
            fresh = len(ARMS) * target * per_path
            return dev + fresh + (dev_inits + len(ARMS)*target)*init
        cadence = 1
        for choice in (1, 2, 4):
            cadence = choice
            if expected(choice) + CLOSE_RESERVE < self.budget.remaining:
                break
        return self.seal("pilot", dict(epsilon=epsilon, cadence=cadence,
                         gradient_ratios=raw_scales, strength_grid=grid,
                         forecast_hours=expected(cadence)/3600, aux_init_seconds=per_init,
                         baseline_init_seconds=start["laboratory_init_seconds"], path_seconds=per_path,
                         prefix_fraction=fraction, numerical=health.get("pilot"),
                         example_png_base64=example))

    def calibrate(self, pilot):
        N, short = self.cfg.novel_count, self.cfg.screen_novel_count
        count = 1 if self.args.smoke else 2
        settings = dict(epsilon=pilot["epsilon"], cadence=pilot["cadence"])
        self.stage = "2: development calibration through 30 novel grids"
        survey = self.decision("selection")
        if survey is None:
            parents = {i: self.job("A", 0., "development", i, short, **settings)
                       for i in range(count)}
            scored, selected = [], {"A": 0.}
            for arm in ARMS[1:]:
                scores = [calibration_score(
                    [self.job(arm, x, "development", i, short, **settings) for i in range(count)],
                    parents) for x in pilot["strength_grid"][arm]]
                scored.extend(scores)
                best = min(scores, key=lambda r: (r["violation"], round(r["risk"], 10),
                                                   r["init_seconds"], r["strength"]))
                selected[arm] = best["strength"]
            survey = self.seal("selection", dict(selected=selected, candidates=scored, horizon=short))
        self.stage = "2: continue selected settings to full horizon"
        full = {a: [self.job(a, survey["selected"][a], "development", i, N, parent=short, **settings)
                    for i in range(count)] for a in ARMS}
        parents = {row["replica"]: row for row in full["A"]}
        if self.decision("development-full") is None:
            self.seal("development-full", dict(rows=[calibration_score(full[a], parents) for a in ARMS]))
        return survey, full

    def execute(self):
        self.progress(force=True)
        pilot = self.pilot()
        self.progress(force=True)
        if self.args.stage == "pilot":
            self.state = "pilot_complete"
            return
        survey, full = self.calibrate(pilot)
        for row in self.decision("development-full")["rows"]:
            if row["violation"] > 0:
                self.warnings.append(f"{row['arm']}: development retention unmatched at full budget.")
        allocation = self.decision("allocation")
        if allocation is None:
            times = {a: 1.15 * max(r["summary"]["active_seconds"]+r["laboratory_init_seconds"]
                                   for r in full[a])+8 for a in ARMS}
            block = sum(times.values())
            count = 1 if self.args.smoke else 8 if block*8+CLOSE_RESERVE <= self.budget.remaining else 6
            if not self.args.smoke and block*count+CLOSE_RESERVE > self.budget.remaining:
                raise ResourceLimit("forecast cannot cover the predeclared six-block minimum")
            allocation = self.seal("allocation", dict(replicas=count, arm_seconds=times,
                projected_hours=block*count/3600, selected=survey["selected"],
                epsilon=pilot["epsilon"], cadence=pilot["cadence"],
                reason="Measured development costs, sealed before fresh outcomes."))
        self.stage = "3: fresh paired assessment"
        self.progress(force=True)
        rows = []
        from .audit import audit_path
        for i in range(allocation["replicas"]):
            order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
            for a in order:
                row = self.job(a, allocation["selected"][a], "confirmation", i, self.cfg.novel_count,
                               epsilon=allocation["epsilon"], cadence=allocation["cadence"])
                if self.args.smoke or self.budget.remaining > CLOSE_RESERVE+300:
                    self.current = row["unit_id"] + " (read-only diagnostic)"
                    diagnostic = audit_path(self.runner, self.store, row)
                    row["diagnostics"] = {**(row.get("diagnostics") or {}), "representation": diagnostic}
                rows.append(row)
            verify_pairing(rows[-len(ARMS):], self.store)
            self.progress(force=True)
        self.stage, self.current = "4: inference and integrity", None
        self.progress(force=True)
        from .analysis import analyze
        if self.decision("analysis") is None:
            self.seal("analysis", analyze(rows, partial=False, draws=100 if self.args.smoke else 2000))
        if self.decision("integrity") is None:
            verified = list(artifacts.iter_units(self.store.root, completed_only=True,
                                                 full=True, check=self.budget.check))
            self.seal("integrity", dict(passed=True, units=len(verified)))
        self.state = "completed"
        self.progress(force=True, finalizing=True)
        self.store.write_json(None, "study_completed.json", dict(protocol=PROTOCOL, allocation=allocation,
                              charged_hours=self.budget.used/3600, time=utc_now()), finalizing=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--notebook", type=Path)
    p.add_argument("--stage", choices=("all", "pilot", "status", "stop", "report"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--clear-stop", action="store_true")
    p.add_argument("--max-paths", type=int)
    p.add_argument("--smoke-stop-at", choices=("accepted", "eviction", "mid_solve", "pretrain", "reference"))
    args = p.parse_args(argv)
    args.root = args.root.resolve()
    args.notebook = args.notebook or (args.root / "results.ipynb" if args.smoke else NOTEBOOK)
    if (args.smoke and args.root.parent == FAMILY) or (not args.smoke and args.root.parent != FAMILY):
        p.error("use a distinct temporary root for smoke; production roots must be directly under Plan 21")
    if not args.smoke and (args.device != "cuda" or args.smoke_stop_at):
        p.error("production uses CUDA and no test interruption hooks")
    if args.clear_stop and not args.resume:
        p.error("--clear-stop requires --resume")
    if args.stage == "status":
        print(json.dumps(read_json(args.root / "status.json"), indent=2))
        return 0
    completed = (args.root / "study_completed.json").is_file()
    if args.stage == "stop":
        if not completed and (args.root / "identity.json").is_file():
            (args.root / "STOP").touch()
        return 0
    if args.stage == "report":
        render_snapshot(args.notebook, read_json(args.root / "report_snapshot.json"))
        return 0
    if completed:
        print("Study already sealed. Use --stage report to refresh the notebook.")
        return 0
    family = args.root if args.smoke else FAMILY
    with writer_lock(family):
        return campaign(args, family)


def campaign(args, family):
    tick = time.perf_counter()
    cfg = configuration(smoke=args.smoke, device=args.device)
    setup_torch(cfg)
    from torchvision.datasets import MNIST
    for train in (True, False):
        MNIST(args.data_root, train=train, download=True)
    data, code = dataset_manifest(args.data_root), sources()
    details = dict(grid=cfg.mapping(), recipe=recipe(cfg).mapping(), arms=list(ARMS),
                   ratios=list(RATIOS), cap_seconds=CAP, close_reserve_seconds=CLOSE_RESERVE,
                   fresh_target=1 if args.smoke else 8, fresh_fallback=1 if args.smoke else 6)
    identity = dict(protocol=PROTOCOL, allocation_family=ALLOCATION_FAMILY,
                    config_hash=content_hash(details), source_hash=content_hash(code),
                    data_hash=content_hash(data), role="smoke" if args.smoke else "production")
    external = file_bytes(family, exclude=args.root)
    charge(time.perf_counter()-tick, "campaign setup and dataset identity", family)
    other = peer_seconds(family, args.root)
    with artifacts.Store(args.root, identity, resume=args.resume, clear_stop=args.clear_stop,
                         max_active_seconds=max(0., CAP-other), max_bytes=100_000_000_000,
                         free_reserve_bytes=10_000_000_000, finalization_reserve_bytes=64_000_000,
                         external_bytes=external) as store:
        budget = RuntimeBudget(store, other_seconds=other, allocation_seconds=CAP)
        study = None
        try:
            if not (store.root / "provenance.json").exists():
                info = {**provenance(cfg, data), **identity, "sources": code, "metric_schema": 1,
                        "artifact_schema": 1}
                store.write_json(None, "provenance.json", info)
                store.write_json(None, "resolved_config.json", details)
                store.write_json(None, "source_snapshot.json",
                                 {name: (REPO/name).read_text() for name in code})
            with store.control.signal_handlers():
                study = Study(args, cfg, store, budget)
                study.execute()
        except (StopRequested, LearnerStop, ResourceLimit) as exc:
            if study:
                study.state, study.reason = "paused", str(exc)
            print(json.dumps(dict(status="paused", reason=str(exc))), flush=True)
            return 2
        except Exception as exc:
            if study:
                study.state, study.reason = "failed", str(exc)
            raise
        finally:
            try:
                if study and study.state != "completed":
                    study.progress(force=True, finalizing=True)
            finally:
                budget.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
