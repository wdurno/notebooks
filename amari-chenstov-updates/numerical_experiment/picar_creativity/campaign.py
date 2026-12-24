"""Bounded, resumable Plan 22 campaign. No physical robot backend is loaded."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.runtime import StopController, sha256_file
from numerical_experiment.picar.storage import JOURNAL_CHECKPOINT_POLICY, RunStore, _atomic_bytes
from numerical_experiment.picar_evaluation_video import assert_unchanged
from numerical_experiment.picar_head_awac.campaign import scalar_state
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_head_awac.model import FrozenFeatures
from numerical_experiment.picar_head_rank.reuse import receipt
from numerical_experiment.picar_stm_shape.model import create_learner
from numerical_experiment.picar_stm_shape.storage import CompactStore, load_compact_state

from . import VERSION
from .acquisition import Acquisition, calibrate, make_bank
from .config import CAP_SECONDS, CONDITIONS, NOTEBOOK, PROJECT, ROOT, SOURCE, TOTAL, seed
from .reuse import load_initial, load_runtime
from .snapshot import publish
from .trajectory import CreativityTrajectory


class Hold(RuntimeError):
    pass


def fingerprints():
    from numerical_experiment.picar_current_context.config import fingerprints as inherited
    plus = list(Path(__file__).parent.glob("*.py"))
    plus += [PROJECT / "numerical_experiment/picar_current_context_tokens_v2.py"]
    return {**inherited(), **{str(p.relative_to(PROJECT)): sha256_file(p) for p in plus
                             if p.name not in ("report.py", "snapshot.py")}}


def test_software(store):
    tests = sorted((PROJECT / "test/unit").glob("test_picar_creativity*.py"))
    if not tests:
        raise Hold("Plan 22 acceptance tests are missing")
    completed = subprocess.run([sys.executable, "-m", "pytest", "-q", *map(str, tests)],
                               text=True, capture_output=True, timeout=600)
    store._write_root("pytest.txt", (completed.stdout + completed.stderr).encode())
    if completed.returncode:
        raise Hold("Phase 0 acceptance failed; see the saved pytest log")
    return {"tests": completed.stdout.strip().splitlines()[-1]}


def read_summary(path):
    receipt(path)
    return json.loads((path / "summary.json").read_text())


def read_progress(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def run(root=ROOT, *, source_root=SOURCE, model_path=None, offline=False, resume=False, support_seconds=0.):
    started = time.monotonic()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "cache/matplotlib"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    torch.set_num_threads(2)
    if not 0 <= support_seconds <= CAP_SECONDS:
        raise ValueError("invalid cumulative acceptance time")
    root = Path(root).resolve()
    saved = read_progress(root / "orchestration/config.json")
    if resume and model_path is None:
        model_path = saved.get("model_path")
    source = load_initial(source_root)
    recipe = Recipe(**source["recipe"])
    identity = {"version": VERSION, "sources": fingerprints(), "checkpoint_policy": JOURNAL_CHECKPOINT_POLICY,
                "source": source["receipts"], "recipe": source["recipe"],
                "theory": sha256_file(PROJECT / "mathematical_overview.ipynb"),
                "model_path": str(Path(model_path).resolve()) if model_path else None,
                "total": TOTAL, "conditions": CONDITIONS, "cap_seconds": CAP_SECONDS}
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root / "orchestration", identity, resume=resume, checkpoint_policy="journal-v1",
                      reserve_bytes=20_000_000_000) as parent:
            if parent.completed:
                return read_summary(parent.root)
            state = parent.load_checkpoint(trusted=True) or {
                "seconds": 0., "units": {}, "charges": {}, "common_count": 4,
                "forecast": 24.5 * 3600, "warnings": [], "timing": [], "diagnostics": []}
            previous_support = state.get("support_seconds", 0.)
            state["support_seconds"] = max(previous_support, support_seconds)
            charged = state["seconds"] + max(0., support_seconds - previous_support)
            active = active_started = active_runner = None
            active_prior = 0.
            phase, arm, last_save, last_report = 0, None, 0., 0.
            runs = {c: read_summary(Path(state["units"]["path-"+c])) for c in CONDITIONS
                    if "path-"+c in state["units"]}
            baseline = read_summary(Path(state["units"]["baseline"])) if "baseline" in state["units"] else None
            branches = (read_summary(Path(state["units"]["development_branches"]))["branches"]
                        if "development_branches" in state["units"] else [])
            operation = "software"

            def elapsed():
                return charged + time.monotonic() - started

            def check(force=False, report=False, status="running"):
                nonlocal last_save, last_report
                now = time.monotonic()
                if not (force or stop.check() or now-last_save >= 20.):
                    return
                if active:
                    state["charges"][active] = active_prior + now - active_started
                state["seconds"] = elapsed() + (20. if status == "running" else 0.)
                done = sum(r["n"] for r in runs.values())
                preview = {"phase": phase, "status": status,
                           "charged_seconds": elapsed(), "remaining_seconds": max(0., CAP_SECONDS-elapsed()),
                           "forecast_seconds": state["forecast"],
                           "completed_intervals": done}
                view = dict(runs)
                if active_runner and arm and arm not in runs:
                    s = active_runner.s
                    preview.update(condition=arm, n=s["n"], fitted_prefix=s["fitted_through"],
                                   pending_rows=s["n"]-s["fitted_through"])
                    view[arm] = s
                row = {**preview, "operation": operation, "unit": active,
                       "completed_units": list(state["units"]),
                       "warnings": state["warnings"][-12:]}
                parent.checkpoint(state, progress=row)
                _atomic_bytes(root / "progress.json", (canonical_json(row)+"\n").encode())
                last_save = now
                if report or now-last_report >= 900.:
                    try:
                        publish(root, preview, runs=view, baseline=baseline, count=state["common_count"],
                                timing=state["timing"], diagnostics=state["diagnostics"], branches=branches,
                                warnings=state["warnings"], build=True)
                    except Exception as exc:
                        print(f"Report refresh failed: {exc}", file=sys.stderr, flush=True)
                        _atomic_bytes(root / "report-error.json", (str(exc)+"\n").encode())
                    else:
                        (root / "report-error.json").unlink(missing_ok=True)
                    last_report = now
                if status == "running":
                    if stop.check():
                        raise InterruptedError("stop requested at committed boundary")
                    if elapsed() >= CAP_SECONDS - 3600:
                        raise Hold("Closing reserve reached; unfinished units remain resumable")
                    if shutil.disk_usage(root).free < 20_000_000_000:
                        raise Hold("20 GB free-space reserve reached")

            def unit(name, settings, body, *, compact=False):
                nonlocal active, active_started, active_prior, active_runner, operation
                operation = name
                cfg = {**identity, "operation": name, "settings": settings}
                suffix = hashlib.sha256(canonical_json(cfg).encode()).hexdigest()[:12]
                path = root / "units" / (name+"-"+suffix)
                if (path / "COMPLETED").exists():
                    result = read_summary(path)
                else:
                    active, active_started = name, time.monotonic()
                    active_prior = state["charges"].get(name, 0.)
                    with RunStore(path, cfg, resume=resume, checkpoint_policy="journal-v1",
                                  reserve_bytes=20_000_000_000) as store:
                        check(force=True, report=True)
                        result = body(CompactStore(store) if compact else store)
                        if fingerprints() != identity["sources"]:
                            raise Hold("Scientific source drift: cannot seal affected unit")
                        result = scalar_state({**result, "unit": str(path), "operation": name,
                                   "active_seconds": active_prior + time.monotonic() - active_started})
                        if store._current is None:
                            store.checkpoint({"stage": "done"})
                        store.complete(result)
                state["units"][name] = str(path)
                active = active_runner = None
                print(canonical_json({"unit": name, "seconds": result["active_seconds"]}), flush=True)
                check(force=True)
                return result

            try:
                check(force=True, report=True)
                software = unit("software", {}, test_software)
                state["diagnostics"] = [{"label": "CPU and mathematical acceptance", "value": software["tests"]}]
                phase = 1
                if not torch.cuda.is_available():
                    raise Hold("CUDA unavailable; no live simulation started")
                operation = "loading frozen models"
                check(force=True, report=True)
                from transformers.utils.logging import disable_progress_bar
                disable_progress_bar()
                model, scorer = load_runtime(source, root, model_path, offline)
                feature_id = source["receipts"]["selection"]["manifest_sha256"]
                initial_state = create_learner(source, "H1", recipe, seed("assessment:paired")).state_dict()

                def runner(store, label, cohort, acquisition, **kwargs):
                    nonlocal active_runner
                    learner = create_learner(source, "H1", recipe, seed(f"{cohort}:paired"))
                    if cohort == "assessment":
                        assert_unchanged(initial_state, learner.state_dict())
                    obj = CreativityTrajectory(learner, FrozenFeatures(model, feature_id), scorer, store,
                        check, model=model, label=label, acquisition=acquisition, phase=cohort,
                        seed=seed(f"{cohort}:paired"),
                        resolution=(320, 240), initial_training_ids=[r["id"] for r in source["train"]], **kwargs)
                    active_runner = obj
                    return obj

                dev_n = 288
                pilot = unit("pilot", {"n": dev_n}, lambda store: runner(store, "R", "development",
                    Acquisition(seed("development:proposals")), total=dev_n, capture_dev=True,
                    checkpoints=(0, dev_n), enforce_readiness=False).run(), compact=True)
                dev = load_compact_state(pilot["unit"])
                replay = dev["replay"]
                if len(replay) < 32:
                    raise Hold("Development collection produced too few accepted actions for a design bank")

                def prepare(store):
                    learner = create_learner(source, "H1", recipe, seed("development:paired"))
                    learner.load_state_dict(dev["learner"])
                    episodes = list(dict.fromkeys(r["episode_id"] for r in replay))
                    groups = [{e for i, e in enumerate(episodes) if i % 3 == j} for j in range(3)]
                    sets = [[r for r in replay if r["episode_id"] in g] for g in groups]
                    sparse = lambda rows, n: rows[::max(1, len(rows)//n)][:n]
                    bank = make_bank(learner, sparse(sets[0], 18), seed("design:bank"))
                    calibration = calibrate(learner, bank, sparse(sets[1], 48),
                                            seed("design:calibrate"), populated=sets[2])
                    store.checkpoint({"bank": bank, "calibration": calibration})
                    return {"calibration": calibration, "bank_count": len(bank)}

                calibrated = unit("calibration", {"pilot": pilot["unit"]}, prepare)
                from numerical_experiment.picar_head_rank.reuse import load_state
                frozen = load_state(Path(calibrated["unit"]))
                bank, calibration = frozen["bank"], frozen["calibration"]
                state["diagnostics"] += [
                    {"label": "V conditional proposal KL", "value": calibration["v"]["mean_kl"]},
                    {"label": "C conditional proposal KL", "value": calibration["c"]["mean_kl"]},
                    {"label": "V/C top proposal agreement", "value": calibration["same_max_fraction"]},
                    {"label": "Decision bank size", "value": len(bank)}]
                if not calibration["matched"] or calibration["same_max_fraction"] > .9:
                    warning = "Weakly differentiated V/C scores on development proposals; interpret the penalty contrast cautiously."
                    if warning not in state["warnings"]:
                        state["warnings"].append(warning)

                def ready(store):
                    from numerical_experiment.picar_current_context.readiness import summarize
                    from numerical_experiment.picar_coaching.trajectory import episode_summary
                    r = runner(store, "HC", "readiness", Acquisition(seed("readiness:proposals"), bank,
                               calibration), total=TOTAL, enforce_readiness=False)
                    r.probe_mode = 1.
                    r.s["replay"] = copy.deepcopy(replay)
                    before = copy.deepcopy(r.learner.state_dict())
                    episodes = r.s["episodes"]
                    for index in range(len(episodes), 24):
                        r.episode(seed(f"readiness:layout:{index}"),
                                  environment=("initial_A", "mid_A", "final_A")[index % 3])
                        r.label()
                        ep = r.s["current"]
                        r.finish_episode()
                        episodes.append(episode_summary(ep))
                        r.save()
                        if summarize(episodes)["maximum_fallback_streak"] >= 3:
                            break
                    assert_unchanged(before, r.learner.state_dict())
                    return summarize(episodes)

                readiness = unit("readiness", {}, ready, compact=True)
                state["timing"] = [{"stage": "Scored development pilot", "active_seconds": pilot["active_seconds"],
                    "free_bytes": shutil.disk_usage(root).free, "reserve_bytes": 20_000_000_000},
                    {"stage": "Tilt and coach live panel", "active_seconds": readiness["active_seconds"],
                     **{k: readiness[j] for k, j in (("p95_seconds", "service_p95_seconds"),
                          ("p99_seconds", "service_p99_seconds"), ("fallback_rate", "fallback_fraction"))
                        if readiness.get(j) is not None}}]
                if not readiness["passed"]:
                    raise Hold("Live action-delivery gate failed; no fresh learning started")
                check(force=True, report=True)
                phase = 2

                def branch_test(store):
                    from .branch import run_branches
                    r = runner(store=_BranchStore(), label="C", cohort="development", acquisition=
                        Acquisition(seed("branch:proposals"), bank, calibration), total=TOTAL)
                    r.s.update(replay=replay, n=dev_n)
                    r.learner.load_state_dict(dev["learner"])
                    return run_branches(r, pilot, store, check)

                branch = unit("development_branches", {}, branch_test)
                branches = branch["branches"]
                del dev, replay
                phase = 3
                panel_mean = sum(ep["interval_count"] for p in pilot["evaluations"] for ep in p["episodes"])
                per_interval = pilot["active_seconds"] / (dev_n + panel_mean)
                panel_seconds = readiness["active_seconds"] / 24
                count = state["common_count"]
                if not state.get("admitted"):
                    for count in (4, 3):
                        forecast = 5*(per_interval*TOTAL + panel_seconds*(16+8*count)) + 16*panel_seconds
                        if elapsed() + forecast < CAP_SECONDS-3600:
                            break
                    else:
                        raise Hold("Measured forecast for all five paths does not fit the remaining cap")
                    state.update(admitted=True, common_count=count, forecast=forecast)
                    check(force=True, report=True)

                def evaluate_baseline(store):
                    r = runner(store, "R", "assessment", Acquisition(seed("assessment:proposals")),
                               total=TOTAL, panel_count=state["common_count"])
                    if r.s["stage"] == "evaluate":
                        r.evaluate()
                    return {"evaluations": r.s["evaluations"], "learner_unchanged": True}

                baseline = unit("baseline", {}, evaluate_baseline, compact=True)
                for arm in CONDITIONS:
                    kwargs = {"total": TOTAL, "initial_evaluations": baseline["evaluations"],
                              "panel_count": state["common_count"]}
                    runs[arm] = unit("path-"+arm, {"condition": arm, "panels": state["common_count"]},
                        lambda store: runner(store, arm, "assessment",
                            Acquisition(seed("assessment:proposals"), bank, calibration), **kwargs).run(),
                        compact=True)
                    state["forecast"] = ((len(CONDITIONS)-len(runs))
                        * sum(r["active_seconds"] for r in runs.values()) / len(runs))
                    check(force=True, report=True)
                arm = None
                phase = 4
                from .audit import audit
                unit("final_audit", {}, lambda store: audit(runs, baseline))
                check(force=True, report=True, status="completed")
                result = {"status": "completed", "charged_seconds": elapsed(), "paths": len(runs),
                          "physical_intervals": sum(r["n"] for r in runs.values())}
                parent.complete(result)
                return result
            except (InterruptedError, Hold) as exc:
                state["warnings"].append(str(exc))
                check(force=True, report=True, status="paused")
                return {"status": "paused", "reason": str(exc), "charged_seconds": elapsed()}
            except BaseException as exc:
                state["warnings"].append(f"{type(exc).__name__}: {exc}")
                check(force=True, report=True, status="failed")
                raise
    finally:
        stop.close()


class _BranchStore:
    """Fresh throwaway learner, no replay/checkpoint writer behind the branches."""

    _current = None

    def load_checkpoint(self, **kwargs):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status", "report", "stop"), nargs="?", default="run")
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--source-root", default=SOURCE, type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--support-seconds", type=float, default=0.,
                        help="Cumulative separately measured acceptance seconds, charged once.")
    args = parser.parse_args()
    if args.command == "report":
        from .report import build_notebook
        build_notebook(args.root, NOTEBOOK)
    elif args.command == "status":
        print((args.root / "progress.json").read_text())
    elif args.command == "stop":
        _atomic_bytes(args.root / "STOP", b"stop requested\n")
    else:
        if args.clear_stop:
            (args.root / "STOP").unlink(missing_ok=True)
        print(canonical_json(run(args.root, source_root=args.source_root,
              model_path=args.model_path, offline=args.offline, resume=args.resume,
              support_seconds=args.support_seconds)), flush=True)
