"""Resumable Fix 12 audit, runtime repair and renewed paired learning."""

import argparse
import copy
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import torch

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.runtime import StopController, check_storage, sha256_file
from numerical_experiment.picar.storage import RunStore, _atomic_bytes
from numerical_experiment.picar_head_awac.campaign import scalar_state
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_head_rank.reuse import receipt, load_state
from numerical_experiment.picar_stm_shape.storage import CompactStore, load_compact_state
from numerical_experiment.picar_stm_shape.metrics import choose, endpoint
from numerical_experiment.picar_stm_shape.model import create_learner
from . import VERSION
from .config import (PROJECT, SOURCE, PREVIOUS, OUTPUT, NOTEBOOK, TOTAL, MAX_HOURS,
                     SHAPES, seed, trajectory_seed, fingerprints)


def old_endpoints(previous):
    result = []
    for path in sorted((Path(previous)/"units").glob("trajectory-*/summary.json")):
        summary = json.loads(path.read_text())
        if summary["settings"]["phase"] == "assessment":
            receipt(path.parent)
            result.append(summary)
    if len(result) != 6:
        raise ValueError("all six sealed Fix11 fresh endpoints are required")
    return sorted(result, key=lambda r: (r["settings"]["replica"], r["settings"]["condition"]))


def fresh_budget(reference, off, fd, baseline, available_hours):
    """Admit only complete paired sets using their selected, measured costs."""
    costs = {label: row["active_seconds"]/3600
             for label, row in (("R", reference), ("O", off), ("F", fd))}
    baseline_cost = baseline["active_seconds"]/3600
    if not all(math.isfinite(value) and value > 0 for value in (*costs.values(), baseline_cost)):
        raise ValueError("fresh allocation requires positive measured selected-path costs")
    paired_cost = (sum(costs.values())+baseline_cost+.1)*1.15
    if available_hours < paired_cost:
        raise TimeoutError("insufficient budget for one complete R/O/F seed")
    return {"assessment_replicas": 2 if available_hours >= 2*paired_cost else 1,
            "mean_trajectory_hours": sum(costs.values())/3,
            "selected_costs_hours": costs, "baseline_hours": baseline_cost,
            "paired_seed_forecast_hours": paired_cost}


def run(root=OUTPUT, *, source_root=SOURCE, previous_root=PREVIOUS, model_path=None,
        offline=False, resume=False, stage="all", support_seconds=0.):
    invocation_started = time.monotonic()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT/"cache/matplotlib"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from transformers.utils import logging
    logging.disable_progress_bar()
    torch.set_num_threads(2)
    root, source_root, previous_root = map(lambda p: Path(p).resolve(), (root, source_root, previous_root))
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("support charge must be finite and nonnegative")
    old_config = root/"orchestration/config.json"
    if resume and old_config.exists() and model_path is None:
        model_path = json.loads(old_config.read_text()).get("model_path")
    from numerical_experiment.picar_stm_shape.reuse import load_source
    source = load_source(source_root)
    base_recipe = Recipe(**source["recipe"])
    previous = old_endpoints(previous_root)
    identity = {"schema_version": 1, "version": VERSION, "sources": fingerprints(),
        "source_root": str(source_root), "previous_root": str(previous_root),
        "reuse": source["receipts"], "previous_receipts": [receipt(r["unit_path"]) for r in previous],
        "recipe": asdict(base_recipe), "model_path": str(Path(model_path).resolve()) if model_path else None,
        "theory_sha256": sha256_file(PROJECT/"mathematical_overview.ipynb"),
        "protocol": {"total": TOTAL, "max_hours": MAX_HOURS, "retention_band": 1.,
                     "assessment_replicas": 2, "initial_train_count": 3361,
                     "runtime_strategy": "full_serial_language_exact_vision_graph_frozen_weight_cache", "readiness_episodes": 24,
                     "frozen_episodes": 128, "development_conditions": list(SHAPES)}}
    if (root/"orchestration/COMPLETED").exists():
        receipt(root/"orchestration")
        saved = json.loads((root/"orchestration/config.json").read_text())
        if canonical_json(saved) != canonical_json(identity):
            raise ValueError("completed campaign identity differs; use its archived producer or a new run root")
        return json.loads((root/"orchestration/summary.json").read_text())
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root/"orchestration", identity, resume=resume,
                      checkpoint_policy="journal-v1", reserve_bytes=20_000_000_000) as parent:
            history = root/"history.ipynb"
            if not history.exists():
                _atomic_bytes(history, NOTEBOOK.read_bytes())
            state = parent.load_checkpoint(trusted=True) or {"charged_seconds": 0.,
                "support_seconds": 0., "completed": [], "unit_charges": {}, "decisions": [],
                "assessment_replicas": 2, "completed_trajectories": 0,
                "forecast": {"remaining_hours": [18., 22.]}}
            state["charged_seconds"] += max(0., support_seconds-state["support_seconds"])
            state["support_seconds"] = max(support_seconds, state["support_seconds"])
            charged, started = state["charged_seconds"], invocation_started
            active = active_started = None
            active_prior, label, last_save = 0., "implementation acceptance", 0.
            state.update(status="running")
            state.pop("error", None)
            state.pop("message", None)

            def elapsed():
                return charged+time.monotonic()-started

            def progress(force=False, final=False):
                nonlocal last_save
                now = time.monotonic()
                if force or now-last_save >= 20 or stop.check():
                    if active is not None:
                        state["unit_charges"][str(active)] = active_prior+now-active_started
                    child = active/"progress.json" if active else None
                    preview = json.loads(child.read_text()) if child and child.exists() else {}
                    preview = {k: v for k, v in preview.items() if k not in ("latest_episode", "curves")}
                    row = {"schema_version": 1, "version": VERSION, "status": state["status"],
                        "stage": label, "charged_seconds": elapsed(), "max_hours": MAX_HOURS,
                        "support_seconds": state["support_seconds"], "completed_units": len(state["completed"]),
                        "completed_trajectories": state["completed_trajectories"],
                        "planned_trajectories": 6+3*state["assessment_replicas"]+int(state.get("correction_run", False)),
                        "active_unit": str(active) if active else None, "active_progress": preview,
                        "forecast": state["forecast"], "decisions": state["decisions"],
                        "readiness": state.get("readiness"),
                        **{k: state[k] for k in ("error", "message") if k in state}}
                    state["charged_seconds"] = elapsed()+(0. if final else 20.)
                    parent.checkpoint(state, progress=row)
                    _atomic_bytes(root/"progress.json", (canonical_json(row)+"\n").encode())
                    last_save = now
                if not final:
                    if stop.check():
                        raise InterruptedError("Fix12 checkpointed; explicit --clear-stop required")
                    if elapsed() >= (MAX_HOURS-1)*3600:
                        raise TimeoutError("Fix12 closing reserve reached; incomplete scope remains resumable")

            def report():
                try:
                    from .report import build_notebook
                    build_notebook(root, NOTEBOOK, base_notebook=history)
                    (root/"report-error.json").unlink(missing_ok=True)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    _atomic_bytes(root/"report-error.json", (canonical_json({"error": message})+"\n").encode())
                    print(canonical_json({"report_error": message}), flush=True)

            def unit(operation, settings, callback, *, compact=False):
                nonlocal active, active_started, active_prior, label
                label = operation
                config = {**identity, "operation": operation, "settings": settings}
                suffix = hashlib.sha256(canonical_json(config).encode()).hexdigest()[:12]
                path = root/"units"/(operation+"-"+suffix)
                if (path/"COMPLETED").exists():
                    receipt(path)
                    result = json.loads((path/"summary.json").read_text())
                else:
                    active, active_started = path, time.monotonic()
                    active_prior = state["unit_charges"].get(str(path), 0.)
                    with RunStore(path, config, resume=resume, checkpoint_policy="journal-v1",
                                  reserve_bytes=20_000_000_000) as raw:
                        store = CompactStore(raw) if compact else raw
                        progress(force=True)
                        result = callback(store)
                        if fingerprints() != identity["sources"]:
                            raise ValueError("scientific source drift; version affected descendants")
                        result = scalar_state({**result, "schema_version": 1, "version": VERSION,
                            "operation": operation, "settings": settings, "unit_path": str(path),
                            "active_seconds": active_prior+time.monotonic()-active_started})
                        if raw._current is None:
                            raw.checkpoint({"stage": "done"})
                        raw.complete(result)
                if str(path) not in state["completed"]:
                    state["completed"].append(str(path))
                active = active_started = None
                state["completed_trajectories"] = sum(Path(p).name.startswith("trajectory-") for p in state["completed"])
                print(canonical_json({"operation": operation, "settings": settings,
                                      "status": "completed", "unit": str(path)}), flush=True)
                progress(force=True)
                report()
                return result

            def software(store):
                tests = sorted((PROJECT/"test/unit").glob("test_picar_action_delivery_*.py"))
                tests += sorted((PROJECT/"test/unit").glob("test_picar_stm_shape_*.py"))
                result = subprocess.run([sys.executable, "-m", "pytest", "-q", *map(str, tests)],
                    capture_output=True, text=True, timeout=600,
                    env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                store._write_root("pytest.txt", (result.stdout+result.stderr).encode())
                if result.returncode:
                    raise RuntimeError(result.stdout+result.stderr)
                with tarfile.open(store.root/"sources.tar.gz", "w:gz") as archive:
                    for name in identity["sources"]:
                        archive.add(PROJECT/name, arcname=name)
                return {"passed": True, "tests": result.stdout.strip().splitlines()[-1]}

            def finish_stage(status):
                state["status"] = status
                progress(force=True, final=True)
                report()
                return {"status": status, "charged_seconds": elapsed()}

            try:
                check_storage(PROJECT/"cache/numerical_experiment/picar", quota_bytes=500_000_000_000,
                              reserve_bytes=20_000_000_000)
                progress(force=True)
                report()
                unit("software", {}, software)
                from .audit import run as artifact_audit
                unit("audit", {}, lambda s: artifact_audit(previous_root, s, progress, source_root=source_root))
                from .coaching import audit as coach_audit
                coaching = unit("coaching", {}, lambda s: coach_audit(s, progress))
                if stage == "audit":
                    return finish_stage("audit_complete")
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is required for the frozen model")
                from numerical_experiment.picar.models import load_qwen_model
                from numerical_experiment.picar_alignment_coverage.model import CoverageStudent
                from numerical_experiment.picar_coaching.initialization import restore_representation
                from numerical_experiment.picar_reward_repair.config import MODEL_SEED, DEFAULT_REFERENCES
                from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
                from numerical_experiment.picar_spatial_student.model import FixedSizeScorer
                from numerical_experiment.picar_head_awac.model import FrozenFeatures
                from .encoder import DeliveryEncoder
                from .trajectory import DeliveryTrajectory
                label = "loading frozen Qwen"
                progress(force=True)
                raw = load_qwen_model(**({"model_path": model_path} if model_path else {}),
                    local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
                    hidden_size=128, context_length=4, return_bins=161,
                    min_pixels=56*56, max_pixels=76800, max_tokens=2048).eval().requires_grad_(False)
                encoder = DeliveryEncoder(raw.encoder).eval()
                from .weights import install
                weight_cache = install(encoder.base)
                encoder.provenance["fix12_frozen_weight_cache"] = weight_cache
                from .parity import source_histories
                from .vision import VisionGraph
                from numerical_experiment.picar_alignment_coverage.model import canonical_inputs
                example = source_histories(source_root, maximum=1)[0]
                encoder.vision_graph = VisionGraph(encoder.base, canonical_inputs(encoder.base, example))
                encoder.provenance["fix12_vision_replay"] = {"kind": "exact_fixed_grid_cuda_graph",
                    "grid": encoder.vision_graph.grid.tolist(), "language": "original full prefill, no KV reuse"}
                del raw
                model = CoverageStudent(encoder)
                restore_representation(model, source["parameters"])
                model.eval().requires_grad_(False)
                references = load_references(DEFAULT_REFERENCES, root/"reference_bundle")
                scorer = FixedSizeScorer(WidthScorer(encoder.base, references, root/"score_cache"))
                feature_identity = source["receipts"]["selection"]["manifest_sha256"]
                from .parity import run as parity_probe
                parity = unit("parity", {}, lambda s: parity_probe(source, source_root, model, s, progress,
                                                                 previous_root=previous_root))
                if not parity["passed"]:
                    return finish_stage("engineering_review_required")
                from .readiness import run as readiness_probe
                ready = unit("readiness", {}, lambda s: readiness_probe(source, model, scorer, s, progress,
                             feature_identity=feature_identity), compact=True)
                state["readiness"] = {k: v for k, v in ready.items() if k not in ("episode_summaries", "settings")}
                if not ready["passed"]:
                    return finish_stage("engineering_review_required")
                if stage == "readiness":
                    return finish_stage("readiness_complete")

                def runner(store, shape, recipe, phase, replica, condition, panels=None, enforce=True):
                    live = create_learner(source, shape, recipe, trajectory_seed(phase, replica))
                    return DeliveryTrajectory(live, FrozenFeatures(model, feature_identity), scorer, store,
                        progress, model=model, phase=phase, replica=replica, label=condition,
                        seed=trajectory_seed(phase, replica), total=TOTAL, resolution=(320, 240),
                        initial_evaluations=panels, enforce_readiness=enforce,
                        initial_training_ids=[r["id"] for r in source["train"]])

                for replica in range(2):
                    old = [r for r in previous if r["settings"]["replica"] == replica]
                    specs = [{"condition": "initialization", "shape": "R", "old": None}, *[
                        {"condition": r["condition"], "shape": r["settings"]["shape"], "old": r} for r in old]]
                    for spec in specs:
                        condition, shape, original = spec["condition"], spec["shape"], spec["old"]
                        recipe = Recipe(**original["settings"]["recipe"]) if original else replace(base_recipe, fd_strength=0.)
                        original_panels = [p for p in old[0]["evaluations"] if p["n"] == TOTAL]
                        settings = {"condition": condition, "shape": shape, "replica": replica,
                                    "source_unit": original["unit_path"] if original else "common initialization"}

                        def frozen(s, shape=shape, recipe=recipe, original=original, panels=original_panels, condition=condition, replica=replica):
                            r = runner(s, shape, recipe, "diagnostic", replica, condition, enforce=False)
                            if original and s._current is None:
                                r.learner.load_state_dict(load_state(original["unit_path"])["learner"])
                            before = copy.deepcopy(r.learner.state_dict())
                            targets = [{"environment": p["environment"], "seeds": [e["seed"] for e in p["episodes"]]}
                                       for p in panels]
                            r.evaluate_panels(targets)
                            from numerical_experiment.picar_evaluation_video import assert_unchanged
                            assert_unchanged(before, r.learner.state_dict())
                            old_panels = ([p for p in original["evaluations"] if p["n"] == TOTAL]
                                          if original else [p for p in old[0]["evaluations"] if p["n"] == 0])
                            return {"evaluations": r.s["evaluations"], "original_evaluations": old_panels,
                                    "learning": False, "new_training_observations": 0}

                        unit("frozen", settings, frozen, compact=True)
                if stage == "frozen":
                    return finish_stage("frozen_complete")

                def baseline(phase, replica):
                    def perform(s):
                        r = runner(s, "R", replace(base_recipe, fd_strength=0.), phase, replica, "R")
                        r.evaluate()
                        return {"evaluations": r.s["evaluations"], "learning": False,
                                "new_training_observations": 0, "shared_baseline": True}
                    return unit("baseline", {"phase": phase, "replica": replica}, perform, compact=True)

                def trajectory(condition, shape, recipe, phase, replica, panels, variant="default"):
                    from numerical_experiment.picar_stm_shape.config import STM_COUNTS
                    settings = {"condition": condition, "shape": shape, "phase": phase, "replica": replica,
                        "seed": trajectory_seed(phase, replica), "recipe": asdict(recipe), "variant": variant,
                        "ltm_parameters": 4193, "stm_parameters": STM_COUNTS[shape], "total": TOTAL}
                    def perform(s):
                        r = runner(s, shape, recipe, phase, replica, condition, panels)
                        return {**r.run(), "condition": condition, "shape": shape, "shared_baseline": True}
                    return unit("trajectory", settings, perform, compact=True)

                panels_baseline = baseline("development", 0)
                panels = panels_baseline["evaluations"]
                developed = []
                for shape in SHAPES:
                    developed.append(trajectory("R" if shape == "R" else shape+"-off", shape,
                        replace(base_recipe, fd_strength=0.), "development", 0, panels))
                    cost = sum(s["active_seconds"] for s in developed)/len(developed)/3600
                    remaining = (6-len(developed)+6)*cost+.75
                    state["forecast"] = {"remaining_hours": [remaining*.9, remaining*1.2],
                        "basis": "Measured complete-path cost after runtime repair",
                        "mean_trajectory_hours": cost}
                    progress(force=True)
                off_selection = choose(developed)
                shape = off_selection["selected_shape"]
                from .calibration import calibrate
                calibration = unit("calibration", {"selected_shape": shape},
                    lambda s: calibrate(source, base_recipe, shape, s, progress))
                if not calibration["passed"]:
                    state["message"] = "FD calibration is not numerically supported; no fresh comparison launched"
                    return finish_stage("engineering_review_required")
                recipes = {k: Recipe(**v) for k, v in calibration["recipes"].items()}
                fd_recipe = recipes[shape]
                fd_results = [trajectory("F", shape, fd_recipe, "development", 0, panels)]
                gap = endpoint(fd_results[0], "initial_A")-off_selection["reference_return"]
                if "correction_run" not in state:
                    state["correction_run"] = False
                    if abs(gap) > 1. and elapsed()/3600 < 10.:
                        strengths = sorted({r["fd_strength"] for r in calibration["candidates"]
                                            if r["shape"] == shape and r["healthy"]
                                            and r.get("median_fd_data_stm_ratio") is not None
                                            and r["median_fd_data_stm_ratio"] > 1e-12})
                        adjacent = [v for v in strengths if (v > fd_recipe.fd_strength if gap < 0 else v < fd_recipe.fd_strength)]
                        if adjacent:
                            candidate = min(adjacent, key=lambda v: abs(math.log(v/fd_recipe.fd_strength)))
                            state["correction_run"], state["correction_strength"] = True, candidate
                            state["decisions"].append({"stage": "development", "reason": "retention mismatch; adjacent FD strength",
                                "initial_gap": gap, "fd_strength": candidate,
                                "numerical_support": {k: v for r in calibration["candidates"]
                                    if r["shape"] == shape and r["fd_strength"] == candidate
                                    for k, v in r.items() if k in ("healthy", "median_fd_data_stm_ratio",
                                                                 "accepted_fits", "measured_fits")}})
                    progress(force=True)
                if state["correction_run"]:
                    fd_results.append(trajectory("F", shape, replace(fd_recipe, fd_strength=state["correction_strength"]),
                                                "development", 0, panels, variant="retention_correction"))
                reference = next(s for s in developed if s["condition"] == "R")
                fd_selection = choose([reference, *fd_results])
                fd_recipe = Recipe(**fd_selection["selected_recipe"])

                def selection(s):
                    selected_off = next(r for r in developed if r["unit_path"] == off_selection["selected_unit"])
                    selected_fd = next(r for r in fd_results if r["unit_path"] == fd_selection["selected_unit"])
                    available = MAX_HOURS-elapsed()/3600-1.
                    allocation = fresh_budget(reference, selected_off, selected_fd, panels_baseline, available)
                    replicas = allocation["assessment_replicas"]
                    note = {"off_selection": off_selection, "fd_selection": fd_selection,
                            "selected_shape": shape, "selected_off_recipe": off_selection["selected_recipe"],
                            "selected_fd_recipe": asdict(fd_recipe), "assessment_replicas": replicas,
                            **allocation, "allocation_chosen_before_fresh": True,
                            "fresh_seeds": [trajectory_seed("assessment", i) for i in range(replicas)]}
                    s.checkpoint(note)
                    return note

                selected = unit("selection", {}, selection)
                state["assessment_replicas"] = selected["assessment_replicas"]
                state["selection"] = selected
                if stage == "development":
                    return finish_stage("development_complete")
                fresh = []
                for replica in range(state["assessment_replicas"]):
                    panels = baseline("assessment", replica)["evaluations"]
                    candidates = [("R", "R", replace(base_recipe, fd_strength=0.)),
                                  ("O", shape, Recipe(**selected["selected_off_recipe"])),
                                  ("F", shape, Recipe(**selected["selected_fd_recipe"]))]
                    if replica % 2:
                        candidates.reverse()
                    for condition, architecture, recipe in candidates:
                        fresh.append(trajectory(condition, architecture, recipe, "assessment", replica, panels))

                def final_audit(s):
                    counts = []
                    for result in developed+fd_results+fresh:
                        runtime = load_compact_state(result["unit_path"])
                        retired = runtime["retired_ids"]
                        replay = [r["id"] for r in runtime["replay"]]
                        if len(retired) != len(set(retired)) or set(retired)&set(replay):
                            raise ValueError("retirement/admission identity failure")
                        if result["n"] < TOTAL or len(result["evaluations"]) != 10:
                            raise ValueError("incomplete trajectory")
                        for environment in ("initial_A", "final_A"):
                            endpoint(result, environment)
                        counts.append({"condition": result["condition"], "phase": result["phase"],
                                       "n": result["n"], "eligible": len(retired)+len(replay)})
                        progress()
                    if sha256_file(PROJECT/"mathematical_overview.ipynb") != identity["theory_sha256"]:
                        raise ValueError("theory notebook changed")
                    return {"passed": True, "counts": counts, "initialization_reused": True,
                            "readiness_passed": ready["passed"], "theory_unchanged": True}
                unit("final_audit", {}, final_audit)
                finish_stage("completed")
                result = {"status": "completed", "version": VERSION, "charged_seconds": elapsed(),
                          "selected_shape": shape, "assessment_replicas": state["assessment_replicas"],
                          "completed_trajectories": len(developed)+len(fd_results)+len(fresh)}
                parent.complete(result)
                report()
                return result
            except (InterruptedError, TimeoutError) as exc:
                state["message"] = str(exc)
                return finish_stage("paused" if isinstance(exc, InterruptedError) else "allocation_limited")
            except Exception as exc:
                state["error"] = f"{type(exc).__name__}: {exc}"
                finish_stage("failed")
                raise
    finally:
        stop.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "status", "report", "stop"), default="run")
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--previous-root", type=Path, default=PREVIOUS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--support-seconds", type=float, default=0.)
    parser.add_argument("--stage", choices=("audit", "readiness", "frozen", "development", "all"), default="all")
    args = parser.parse_args()
    if args.command == "stop":
        args.root.mkdir(parents=True, exist_ok=True)
        _atomic_bytes(args.root/"STOP", b"stop requested\n")
    elif args.command == "status":
        print((args.root/"progress.json").read_text())
    elif args.command == "report":
        from .report import build_notebook
        build_notebook(args.root, NOTEBOOK, base_notebook=args.root/"history.ipynb")
    else:
        if args.clear_stop:
            (args.root/"STOP").unlink(missing_ok=True)
        print(canonical_json(run(args.root, source_root=args.source_root, previous_root=args.previous_root,
            model_path=args.model_path, offline=args.offline, resume=args.resume,
            stage=args.stage, support_seconds=args.support_seconds)), flush=True)
