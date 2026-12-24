"""Resumable Plan 20 Fix 2 calibration and five-condition assessment."""

import argparse
from math import sqrt
import json
import os
from pathlib import Path
import statistics
import time
import traceback

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory.control import ResourceLimit, StopRequested, utc_now
from mnist_experiment.fisher_memory.learner import StopRequested as LearnerStop
from mnist_experiment.fisher_memory_grid_registration.data import MNISTSource
from mnist_experiment.fisher_memory_regression.config import content_hash
from mnist_experiment.fisher_memory_regression.runtime import dataset_manifest, provenance, setup_torch
from mnist_experiment.variance_governor.run import retention
from . import ALLOCATION_FAMILY, PROTOCOL
from .analysis import analyze
from .config import (
    DATA, FAMILY, HISTORICAL, NOTEBOOK, POLICIES, REPO, RHO_GRID, ROOT, SEED,
    configuration, recipe, settings_rows,
)
from .runner import Runner, record
from .runtime import (
    CAP_SECONDS, CLOSE_RESERVE, RuntimeBudget, file_bytes, peer_seconds, read_json, sources, writer_lock,
)


def candidate(rows, parents, rho):
    """Compare exactly matched development horizons and use paths as units."""
    violations, risks, fractions = [], [], []
    for row in sorted(rows, key=lambda r: r["replica"]):
        parent = parents[row["replica"]]
        if row["plan_hash"] != parent["plan_hash"] or row["N"] > parent["N"]:
            raise ValueError("candidate and parent development paths have different plans")
        a, b = retention(row), retention({**parent, "metrics": parent["metrics"][:row["N"] + 1]})
        violations.append(max(0., *(abs(x - y) - .1 for x, y in zip(a, b)), *(x - .5 for x in a)))
        risks.append(row["novel_auc"])
        fractions.append(statistics.mean(2 <= f["governor_stm_selected"] <= 16 for f in row["fits"]))
    return dict(rho=rho, violation=max(violations), risk=statistics.mean(risks),
        replica_risks=risks, partial_2_16=statistics.mean(fractions), paths=len(rows),
        seconds=statistics.mean(r["learning_seconds"] for r in rows))


def choose(candidates):
    best = min(candidates, key=lambda x: (x["violation"], x["risk"]))
    competitive = []
    for c in candidates:
        if c["violation"] != best["violation"]:
            continue
        d = [a - b for a, b in zip(c["replica_risks"], best["replica_risks"], strict=True)]
        se = statistics.stdev(d) / sqrt(len(d)) if len(d) > 1 else 0.
        if statistics.mean(d) <= se:
            competitive.append(c)
    return min(competitive, key=lambda x: (-x["partial_2_16"], x["seconds"], x["rho"]))


def historical_context():
    unit = "decision-analysis"
    p = HISTORICAL / "units" / unit
    if not (HISTORICAL / "study_completed.json").is_file() or not (p / "COMPLETED").is_file():
        return {}
    # Read scalar history only. These outcomes informed the relative rule.
    a = read_json(p / "result.json")["comparisons"]
    return dict(source=str(p.relative_to(REPO)), pairs=a["F->G"]["n_pairs"],
        gain=a["F->G"]["auc_gain"], replay_reference=a["R->G"]["efficiency"]["point"],
        frozen_percent=99.29, infeasible_percent=99.93)


class Study:
    def __init__(self, args, cfg, store, budget):
        self.args, self.cfg, self.store, self.budget = args, cfg, store, budget
        self.source = MNISTSource(args.data_root)
        self.records = [record(store, e["unit_id"]) for e in store.iter_units(completed_only=True)
                        if e["metadata"].get("kind") == "grid_registration_trajectory"]
        self.historical = historical_context()
        self.state, self.stage, self.current = "running", "Fix 2A: timing pilot", None
        self.current_n, self.last_report, self.reason, self.new_paths = 0, -float("inf"), None, 0
        self.warnings = []

    def decision(self, name):
        unit = "decision-" + name
        return read_json(self.store.unit_path(unit) / "result.json") if self.store.is_complete(unit) else None

    def seal(self, name, value):
        previous = self.decision(name)
        if previous is not None:
            if value != previous:
                raise artifacts.ImmutableError(f"sealed decision changed: {name}")
            return previous
        unit = "decision-" + name
        self.store.begin(unit, dict(kind="fix2_decision", name=name))
        self.store.write_json(unit, "result.json", value)
        self.store.complete(unit)
        return value

    def progress(self, *, force=False, finalizing=False, novel_count=None, **_):
        if not finalizing:
            self.budget.check()
        if novel_count is not None:
            self.current_n = novel_count
        selection = self.decision("selection") or {}
        allocation = self.decision("fresh-allocation") or dict(replicas=self.args.replicas)
        fresh = [r for r in self.records if r["partition"] == "confirmation"]
        ready = self.decision("readiness") or {}
        done = {(r["replica"], r["policy"]) for r in fresh}
        missing = [(i, p) for i in range(allocation["replicas"]) for p in POLICIES if (i, p) not in done]
        cost = allocation.get("policy_seconds")
        forecast = (sum(cost[p] for _, p in missing) / 3600 if cost else
                    len(missing) * ready["parent_seconds"] / 3600 if ready else None)
        blocks = sum(all((i, p) in done for p in POLICIES) for i in range(allocation["replicas"]))
        status = dict(status=self.state, stage=self.stage, current=self.current, novel_count=self.current_n,
            charged_hours=self.budget.used / 3600, remaining_hours=self.budget.remaining / 3600,
            complete_fresh_blocks=blocks, planned_fresh_blocks=allocation["replicas"],
            completed_paths=len(self.records), complete_paths=len(fresh), planned_paths=5 * allocation["replicas"],
            heartbeat=utc_now(), warnings=self.warnings, reason=self.reason, pid=os.getpid(),
            forecast_hours=forecast, forecast_scope="remaining fresh paths, excluding unfinished development")
        self.store.write_json(None, "status.json", status, finalizing=True)
        if not force and time.monotonic() - self.last_report < 900:
            return
        compact = [{**r, "fits": [{k: v for k, v in f.items()
                    if k not in ("governor_spectrum", "archive_compression")} for f in r["fits"]]}
                   for r in self.records]
        snapshot = dict(protocol=PROTOCOL, progress=status, settings=settings_rows(), records=compact,
            analysis=self.decision("analysis") or analyze(self.records, draws=100),
            selection=selection, readiness=ready, historical=self.historical,
            screens=self.decision("survey") or {}, audits=[a for i in range(3)
                if (a := self.decision(f"response-audit-{i}")) is not None], artifact_root=str(self.store.root))
        self.store.write_json(None, "report_snapshot.json", snapshot, finalizing=True)
        self.last_report = time.monotonic()
        try:
            from .report import publish
            publish(snapshot, self.args.notebook, self.store)
        except Exception as exc:
            print(f"Notebook render failed; committed artifacts are safe: {exc}", flush=True)
            traceback.print_exc()
            message = "Notebook render failed; use status.json or rebuild with --stage report."
            if message not in self.warnings:
                self.warnings.append(message)

    def job(self, policy, replica, partition, *, rho=None, target=None):
        target = self.cfg.novel_count if target is None else target
        key = policy.replace(" ", "-") + (f"-rho{rho:g}" if rho is not None else "")
        previous = [r for r in self.records if r["governor_key"] == key and
                    r["replica"] == replica and r["partition"] == partition]
        if found := next((r for r in previous if r["N"] == target), None):
            return found
        if self.budget.remaining < (0 if self.args.smoke else CLOSE_RESERVE):
            raise ResourceLimit("protecting the Fix 2 closing reserve")
        parent = max((r["N"] for r in previous if r["N"] < target), default=None)
        self.current, self.current_n = f"{partition}/{replica}/{key}/n{target}", parent or 0
        self.progress()
        runner = Runner(self.cfg, self.store, self.source, self.budget, policy=policy, key=key, rho=rho,
            on_progress=self.progress, stop_at=self.args.smoke_stop_at)
        row = runner.run_policy(partition + "--grid", replica, partition, recipe(self.cfg, policy),
            target=target, parent_target=parent, capture=partition == "development" and policy == "F")
        self.records.append(row)
        self.new_paths += 1
        print(json.dumps(dict(event="trajectory_completed", policy=policy, replica=replica, partition=partition,
            rho=rho, target=target, novel_auc=row["novel_auc"], seconds=row["active_seconds"],
            charged_hours=self.budget.used / 3600)), flush=True)
        self.progress(force=True)
        if self.args.max_paths and self.new_paths >= self.args.max_paths:
            raise StopRequested("bounded invocation path limit")
        return row

    def calibrate(self, first):
        if selected := self.decision("selection"):
            return selected
        self.stage = "Fix 2B: relative budget development survey"
        smoke = self.args.smoke
        ndev = 1 if smoke else 2
        grid = (.20,) if smoke else RHO_GRID
        n, short = self.cfg.novel_count, self.cfg.screen_novel_count if smoke else 30
        screens = [self.job("Relative G", 0, "development", rho=rho, target=short) for rho in grid]
        screen_scores = [candidate([row], {0: first}, row["rho"]) for row in screens]
        if self.decision("survey") is None:
            self.seal("survey", dict(horizon=short, candidates=screen_scores))
        parents = {i: self.job("F", i, "development") for i in range(ndev)}
        controls = [self.job(p, i, "development") for i in range(ndev) for p in ("Frozen", "K8")]
        scope = self.decision("development-scope")
        if scope is None:
            # Use measured seconds per actual fit, not per novel example.
            rates = [r["active_seconds"] / len(r["fits"]) for r in screens]
            estimate = max(rates) * max(len(r["fits"]) for r in parents.values())
            controls_cost = max(r["active_seconds"] for r in [*parents.values(), *controls])
            per_block = 1.20 * (4 * controls_cost + estimate) + 120
            all_candidate_cost = estimate * ndev * len(grid)
            full = self.budget.remaining > CLOSE_RESERVE + 600 + self.args.replicas * per_block + all_candidate_cost
            finalists = list(grid)
            if not full and len(grid) > 2:
                lead = choose(screen_scores)["rho"]
                runner_up = choose([c for c in screen_scores if c["rho"] != lead])["rho"]
                finalists = [lead, runner_up]
            scope = self.seal("development-scope", dict(finalists=finalists,
                projected_full_governor_seconds=estimate, full_survey=full or len(grid) <= 2,
                reason="Timing forecast protects paired fresh blocks and closing reserve."))
        scores = []
        for rho in scope["finalists"]:
            rows = [self.job("Relative G", i, "development", rho=rho) for i in range(ndev)]
            scores.append(candidate(rows, parents, rho))
        winner = choose(scores)
        return self.seal("selection", dict(rho=winner["rho"], retention_matched=winner["violation"] == 0.,
            finalists=scores, tie_policy="deterministic_projected_coordinates", cadence=1,
            covariance_method="exact_gaussian", partial_2_16=winner["partial_2_16"]))

    def audits(self, first, selected):
        from .audit import run_snapshot
        self.stage = "Fix 2A/B: paired conditional response audits"
        snapshots = self.store.load_checkpoint(first["unit_id"])["snapshots"]
        targets = (1, 50, 100) if not self.args.smoke else (1, 2, 3)
        unresolved = 0
        for i, n in enumerate(targets):
            name = f"response-audit-{i}"
            result = self.decision(name)
            if result is None:
                snapshot = min(snapshots, key=lambda s: (abs(s["n"] - n), s["n"]))
                result = run_snapshot(snapshot, self.cfg, selected["rho"], 3 if self.args.smoke else 16,
                                      self.budget.check)
                result.update(parent=first["unit_id"], target_n=n)
                self.seal(name, result)
                self.progress(force=True)
            unresolved += any(f["k"] and f["paired_delta_interval"][0] <= 0 <= f["paired_delta_interval"][1]
                              for f in result["fits"])
        if unresolved:
            self.warnings.append(f"In {unresolved}/3 conditional audits at least one paired variance change was unresolved.")

    def allocate(self, selected):
        if frozen := self.decision("fresh-allocation"):
            return frozen
        costs = {}
        for p in POLICIES:
            candidates = [r for r in self.records if r["partition"] == "development" and
                r["N"] == self.cfg.novel_count and r["policy"] == ("F" if p == "R" else p)
                and (p != "Relative G" or r["rho"] == selected["rho"])]
            costs[p] = max(r["active_seconds"] for r in candidates)
        block = 1.25 * sum(costs.values()) + 150.
        count = min(self.args.replicas, int(max(0., self.budget.remaining - CLOSE_RESERVE) / block))
        if count < 1:
            raise ResourceLimit("cannot forecast a complete fresh block inside the allowance")
        return self.seal("fresh-allocation", dict(replicas=count, policy_seconds=costs,
            policies=list(POLICIES), projected_seconds=block * count,
            reason="Measured path costs; sealed before opening fresh evidence."))

    def execute(self):
        self.progress(force=True)
        first = self.job("F", 0, "development")
        if self.decision("readiness") is None:
            self.seal("readiness", dict(status="passed", parent_seconds=first["active_seconds"],
                parent_unit=first["unit_id"], parent_fits=len(first["fits"])))
            self.progress(force=True)
        if self.args.stage == "pilot":
            self.state = "pilot_complete"
            return
        selected = self.calibrate(first)
        if not selected["retention_matched"]:
            self.warnings.append("Development retention missed working tolerances; continuing with best valid candidate.")
        if selected["partial_2_16"] < .70:
            self.warnings.append("The selected development rule rarely kept 2–16 STM directions open.")
        self.audits(first, selected)
        if self.args.stage == "calibrate":
            self.state = "calibration_complete"
            return
        allocation = self.allocate(selected)
        self.stage = "Fix 2C: fresh five-condition blocks"
        if allocation["replicas"] < 3:
            self.warnings.append("Fewer than three complete pairs planned; precision will be weak.")
        self.progress(force=True)
        for i in range(allocation["replicas"]):
            for policy in POLICIES[i % 5:] + POLICIES[:i % 5]:
                self.job(policy, i, "confirmation", rho=selected["rho"] if policy == "Relative G" else None)
        self.stage, self.current = "Fix 2D: final inference and integrity", None
        self.progress(force=True)
        if self.decision("analysis") is None:
            self.seal("analysis", analyze(self.records, draws=100 if self.args.smoke else 2000, partial=False))
        if self.decision("integrity") is None:
            units = list(artifacts.iter_units(self.store.root, completed_only=True, full=True, check=self.budget.check))
            self.seal("integrity", dict(status="passed", units=len(units)))
        self.state = "completed"
        self.progress(force=True, finalizing=True)
        self.store.write_json(None, "study_completed.json", dict(protocol=PROTOCOL, allocation=allocation,
            charged_hours=self.budget.used / 3600, time=utc_now()))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--stage", choices=("all", "pilot", "calibrate", "status", "stop", "report"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-stop-at", choices=("pretrain", "accepted", "eviction", "mid_solve"))
    parser.add_argument("--replicas", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--max-paths", type=int)
    args = parser.parse_args(argv)
    args.root = args.root.absolute()
    if args.smoke and args.root == ROOT:
        parser.error("smoke needs a separate --root")
    if args.notebook is None:
        args.notebook = args.root / "results.ipynb" if args.smoke else NOTEBOOK
    if (args.device != "cuda" or args.smoke_stop_at) and not args.smoke:
        parser.error("production requires CUDA and no artificial interruptions")
    return args


def main(argv=None):
    args = arguments(argv)
    if args.stage == "status":
        print(json.dumps(read_json(args.root / "status.json"), indent=2))
        return 0
    if args.stage == "stop":
        if (args.root / "study_completed.json").is_file():
            raise ValueError("study is already complete")
        (args.root / "STOP").touch()
        return 0
    if args.stage == "report":
        from .report import publish
        publish(read_json(args.root / "report_snapshot.json"), args.notebook)
        return 0
    if (args.root / "study_completed.json").is_file():
        print("Study already complete. Use --stage report to render from sealed results.")
        return 0
    with writer_lock():
        return run_campaign(args)


def run_campaign(args):
    cfg = configuration(smoke=args.smoke, device=args.device)
    started = time.perf_counter()
    setup_torch(cfg)
    from torchvision.datasets import MNIST
    for train in (True, False):
        MNIST(args.data_root, train=train, download=True)
    data, code = dataset_manifest(args.data_root), sources()
    identity = dict(protocol=PROTOCOL, allocation_family=ALLOCATION_FAMILY,
        role="smoke" if args.smoke else "production", config_hash=content_hash(cfg.mapping()),
        source_hash=content_hash(code), data_hash=content_hash(data), replica_limit=args.replicas)
    # Startup time is kept in its own ledger entry, including across resumes.
    from .runtime import PREP, atomic_json
    tally = read_json(PREP) if PREP.exists() else dict(charged_seconds=0., entries=[])
    seconds = time.perf_counter() - started
    tally["charged_seconds"] += seconds
    tally["entries"].append(dict(seconds=seconds, reason="campaign startup and dataset check", time=utc_now()))
    atomic_json(PREP, tally)
    other = peer_seconds(args.root)
    with artifacts.Store(args.root, identity, resume=args.resume, clear_stop=args.clear_stop,
            max_active_seconds=max(0., CAP_SECONDS - other), max_bytes=100_000_000_000,
            free_reserve_bytes=10_000_000_000, finalization_reserve_bytes=64_000_000,
            external_bytes=file_bytes(FAMILY, exclude=args.root)) as store:
        budget = RuntimeBudget(store, other_seconds=other, allocation_seconds=CAP_SECONDS)
        study = None
        try:
            if not (args.root / "provenance.json").is_file():
                details = provenance(cfg, data)
                details.update(protocol=PROTOCOL, sources=code, source_hash=content_hash(code),
                    metric_schema=1, artifact_schema=1)
                store.write_json(None, "provenance.json", details)
                store.write_json(None, "resolved_config.json", cfg.mapping())
                store.write_json(None, "source_snapshot.json", dict(sources=code,
                    text={name: (REPO / name).read_text() for name in code}))
            with store.control.signal_handlers():
                study = Study(args, cfg, store, budget)
                study.execute()
        except (StopRequested, LearnerStop, ResourceLimit) as exc:
            if study is not None:
                study.state, study.reason = "paused", str(exc)
            print(json.dumps(dict(status="paused", reason=str(exc))), flush=True)
            return 2
        except Exception as exc:
            if study is not None:
                study.state, study.reason = "failed", str(exc)
            raise
        finally:
            try:
                if study is not None and study.state != "completed":
                    study.progress(force=True, finalizing=True)
            finally:
                budget.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
