"""Bounded, resumable STM-shape development and fresh paired assessment."""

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
from . import VERSION
from .config import (PROJECT, SOURCE, OUTPUT, NOTEBOOK, TOTAL, MAX_HOURS, SHAPES,
                     STM_COUNTS, seed, trajectory_seed, fingerprints)
from .metrics import choose, endpoint, correction_required


def run(root=OUTPUT, *, source_root=SOURCE, model_path=None, offline=False,
        resume=False, stage="all", support_seconds=0.):
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT/"cache/matplotlib"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(2)
    root, source_root = Path(root).resolve(), Path(source_root).resolve()
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("support charge must be finite and nonnegative")
    if (root/"orchestration/COMPLETED").exists():
        receipt(root/"orchestration")
        return json.loads((root/"orchestration/summary.json").read_text())
    previous = root/"orchestration/config.json"
    if resume and previous.exists():
        old = json.loads(previous.read_text())
        if model_path is None:
            model_path = old.get("model_path")
        if Path(old["source_root"]).resolve() != source_root:
            raise ValueError("resume initialization source differs")
    from .reuse import load_source
    source = load_source(source_root)
    # An explicitly inherited model-path override is optional reuse, not a
    # software dependency. Fresh clones keep the pinned project-cache loader.
    if model_path is None:
        model_path = source.get("model_path")
    base_recipe = Recipe(**source["learner"]["recipe"])
    if (base_recipe.rank, base_recipe.capacity, base_recipe.steps) != (64, 256, 3):
        raise ValueError("source recipe differs from fixed Fix11 contract")
    identity = {"schema_version": 1, "version": VERSION, "sources": fingerprints(),
        "source_root": str(source_root), "reuse": source["receipts"],
        "recipe": asdict(base_recipe), "shapes": SHAPES, "stm_counts": STM_COUNTS,
        "model_path": str(Path(model_path).resolve()) if model_path else None,
        "theory_sha256": sha256_file(PROJECT/"mathematical_overview.ipynb"),
        "protocol": {"total": TOTAL, "max_hours": MAX_HOURS, "retention_band": 1.,
                     "assessment_replicas": 2, "initial_train_count": 3361,
                     "development_seed": trajectory_seed("development", 0),
                     "fresh_seeds": [trajectory_seed("assessment", i) for i in range(2)]}}
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root/"orchestration", identity, resume=resume,
                      checkpoint_policy="journal-v1", reserve_bytes=20_000_000_000) as parent:
            history = root/"history.ipynb"
            if not history.exists():
                _atomic_bytes(history, NOTEBOOK.read_bytes())
            state = parent.load_checkpoint(trusted=True) or {
                "charged_seconds": 0., "support_seconds": 0., "completed": [],
                "unit_charges": {}, "decisions": [], "completed_trajectories": 0,
                "assessment_replicas": 2, "forecast": {"remaining_hours": [18., 21.]}}
            state["charged_seconds"] += max(0., support_seconds-state["support_seconds"])
            state["support_seconds"] = max(support_seconds, state["support_seconds"])
            start, charged = time.monotonic(), state["charged_seconds"]
            active, active_start, active_prior, label = None, None, 0., "software"
            last_save = 0.
            state.update(status="running")
            state.pop("error", None)
            state.pop("message", None)

            def elapsed():
                return charged+time.monotonic()-start

            def progress(force=False, final=False):
                nonlocal last_save
                now = time.monotonic()
                if force or now-last_save >= 20 or stop.check():
                    if active is not None and active_start is not None:
                        state["unit_charges"][str(active)] = active_prior+now-active_start
                    child_path = active/"progress.json" if active else None
                    child = json.loads(child_path.read_text()) if child_path and child_path.exists() else {}
                    child = {k: v for k, v in child.items() if k not in ("latest_episode", "curves")}
                    row = {"schema_version": 1, "version": VERSION, "status": state["status"],
                        "stage": label, "charged_seconds": elapsed(), "max_hours": MAX_HOURS,
                        "support_seconds": state["support_seconds"], "completed_units": len(state["completed"]),
                        "completed_trajectories": state["completed_trajectories"],
                        "planned_trajectories": 5+3*state["assessment_replicas"]+int(state.get("correction_run", False)),
                        "active_unit": str(active) if active else None, "active_progress": child,
                        "forecast": state["forecast"], "decisions": state["decisions"],
                        **{k: state[k] for k in ("error", "message") if k in state}}
                    # At most twenty seconds of conservatively charged work
                    # survive an unannounced kill between orchestration writes.
                    state["charged_seconds"] = elapsed()+(0. if final else 20.)
                    parent.checkpoint(state, progress=row)
                    _atomic_bytes(root/"progress.json", (canonical_json(row)+"\n").encode())
                    last_save = now
                if not final:
                    if stop.check():
                        raise InterruptedError("Fix11 checkpointed; explicit --clear-stop required")
                    if elapsed() >= 23.*3600:
                        raise TimeoutError("Fix11 closing reserve reached; incomplete work is resumable")

            def report():
                try:
                    from .report import build_notebook
                    build_notebook(root, NOTEBOOK, base_notebook=history)
                    (root/"report-error.json").unlink(missing_ok=True)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    _atomic_bytes(root/"report-error.json", (canonical_json({"error": message})+"\n").encode())
                    print(canonical_json({"report_error": message}), flush=True)

            def unit(operation, settings, callback, compact=False):
                nonlocal active, active_start, active_prior, label
                label = operation
                config = {**identity, "operation": operation, "settings": settings}
                suffix = hashlib.sha256(canonical_json(config).encode()).hexdigest()[:12]
                path = root/"units"/(operation+"-"+suffix)
                if (path/"COMPLETED").exists():
                    receipt(path)
                    result = json.loads((path/"summary.json").read_text())
                else:
                    active, active_start = path, time.monotonic()
                    active_prior = state["unit_charges"].get(str(path), 0.)
                    with RunStore(path, config, resume=resume, checkpoint_policy="journal-v1",
                                  reserve_bytes=20_000_000_000) as raw:
                        if compact:
                            from .storage import CompactStore
                            store = CompactStore(raw)
                        else:
                            store = raw
                        progress(force=True)
                        result = callback(store)
                        if fingerprints() != identity["sources"]:
                            raise ValueError("scientific source drift; version affected descendants")
                        result = scalar_state({**result, "schema_version": 1, "version": VERSION,
                            "operation": operation, "settings": settings, "unit_path": str(path),
                            "active_seconds": active_prior+time.monotonic()-active_start})
                        if raw._current is None:
                            raw.checkpoint({"stage": "done"})
                        raw.complete(result)
                if str(path) not in state["completed"]:
                    state["completed"].append(str(path))
                active, active_start = None, None
                print(canonical_json({"operation": operation, "settings": settings,
                                      "status": "completed", "unit": str(path)}), flush=True)
                progress(force=True)
                report()
                return result

            def software(store):
                tests = sorted((PROJECT/"test/unit").glob("test_picar_stm_shape_*.py"))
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

            try:
                check_storage(PROJECT/"cache/numerical_experiment/picar",
                              quota_bytes=500_000_000_000, reserve_bytes=20_000_000_000)
                unit("software", {}, software)
                unit("reuse", {}, lambda store: {
                    "receipts": source["receipts"], "initial_training_histories": len(source["train"]),
                    "ltm_parameters": 4193, "ewc_rank": 64,
                    "new_initialization_observations": 0, "initial_pi_used": False})
                if stage == "software":
                    state["status"] = "software_complete"
                    progress(force=True, final=True)
                    report()
                    return {"status": state["status"]}
                from .numerics import calibrate
                calibration = unit("calibration", {}, lambda store:
                    calibrate(source, base_recipe, store, progress))
                recipes = {key: Recipe(**value) for key, value in calibration["recipes"].items()}
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA required for the frozen vision/language model")
                from .model import create_learner
                from .trajectory import ShapeTrajectory
                from numerical_experiment.picar.models import load_qwen_model
                from numerical_experiment.picar_alignment_coverage.model import CoverageEncoder, CoverageStudent
                from numerical_experiment.picar_head_awac.model import FrozenFeatures
                from numerical_experiment.picar_coaching.initialization import restore_representation
                from numerical_experiment.picar_reward_repair.config import MODEL_SEED, DEFAULT_REFERENCES
                from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
                from numerical_experiment.picar_spatial_student.model import FixedSizeScorer
                label = "loading frozen Qwen"
                progress(force=True)
                tick = time.monotonic()
                raw = load_qwen_model(**({"model_path": model_path} if model_path else {}),
                    local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
                    hidden_size=128, context_length=4, return_bins=161,
                    min_pixels=56*56, max_pixels=76800, max_tokens=2048).eval().requires_grad_(False)
                encoder = CoverageEncoder(raw.encoder).eval()
                del raw
                model = CoverageStudent(encoder)
                restore_representation(model, source["parameters"])
                model.eval().requires_grad_(False)
                load_seconds = time.monotonic()-tick
                references = load_references(DEFAULT_REFERENCES, root/"reference_bundle")
                scorer = FixedSizeScorer(WidthScorer(encoder.base, references, root/"score_cache"))
                feature_identity = source["receipts"]["selection"]["manifest_sha256"]

                def resource(store):
                    features = FrozenFeatures(model, feature_identity)
                    from numerical_experiment.picar_head_awac.data import unpack_history
                    # One actual frozen-model inference profile; no new
                    # observation or archive insertion is needed for this probe.
                    from numerical_experiment.picar_head_rank.reuse import load_state as initial_state
                    media = source_root/"units/development-26497be7fbfb"
                    saved = initial_state(media)
                    episode = saved["episodes"][0]
                    payload = torch.load(episode["episode_artifact"], weights_only=True, map_location="cpu")
                    first = next(r for r in payload["rows"] if r.get("history"))
                    from numerical_experiment.picar.storage import FrameStore
                    frames = FrameStore(media/"frames", readonly=True)
                    history_batch = unpack_history(first["history"], frames)
                    timings = []
                    for i in range(3):
                        encoder.clear_caches()
                        features.clear()
                        tick = time.monotonic()
                        value = features(history_batch)
                        torch.cuda.synchronize()
                        timings.append(time.monotonic()-tick)
                        if value.shape != (128,):
                            raise ValueError("restored representation has wrong shape")
                        progress()
                    scoring, retirements = [], {}
                    for row in payload["rows"][:3]:
                        tick = time.monotonic()
                        scorer.score_rgb(frames.get(row["frame_ref"]))
                        scoring.append(time.monotonic()-tick)
                        progress()
                    for shape in SHAPES:
                        disposable = create_learner(source, shape, recipes[shape], seed("resource"))
                        samples = []
                        for record in source["train"][:3]:
                            tick = time.monotonic()
                            disposable.retire(record)
                            samples.append({"total_seconds": time.monotonic()-tick,
                                            "compression_seconds": disposable.archive.diagnostics().get("compression_seconds")})
                            progress()
                        retirements[shape] = samples
                    store.checkpoint({"timings": timings, "scoring": scoring, "retirements": retirements})
                    return {"model_load_seconds": load_seconds, "inference_seconds": timings,
                        "scoring_seconds": scoring, "retirement_profile": retirements,
                        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                        "head_profile": calibration.get("timings", {}),
                        "forecast_hours": [15., 23.5]}

                unit("resource", {}, resource)
                state["forecast"] = {"remaining_hours": [15., 21.],
                    "basis": "Cached head/inference measurements; first full path refines scoring/evaluation costs."}
                if stage == "resource":
                    state["status"] = "resource_complete"
                    progress(force=True, final=True)
                    report()
                    return {"status": state["status"]}

                def baseline(phase, replica):
                    def perform(store):
                        live = create_learner(source, "R", recipes["R"], trajectory_seed(phase, replica))
                        runner = ShapeTrajectory(live, FrozenFeatures(model, feature_identity),
                            scorer, store, progress, model=model, phase=phase, replica=replica,
                            label="R", seed=trajectory_seed(phase, replica), total=TOTAL,
                            resolution=(320, 240), initial_training_ids=[r["id"] for r in source["train"]])
                        runner.evaluate()
                        return {"evaluations": runner.s["evaluations"], "learning": False,
                                "new_training_observations": 0, "shared_baseline": True}
                    return unit("baseline", {"phase": phase, "replica": replica}, perform, compact=True)

                def trajectory(condition, shape, recipe, phase, replica, panels, variant="default"):
                    settings = {"condition": condition, "shape": shape, "phase": phase, "replica": replica,
                        "seed": trajectory_seed(phase, replica), "recipe": asdict(recipe), "variant": variant,
                        "ltm_parameters": 4193, "stm_parameters": STM_COUNTS[shape], "total": TOTAL}
                    def perform(store):
                        live = create_learner(source, shape, recipe, trajectory_seed(phase, replica))
                        runner = ShapeTrajectory(live, FrozenFeatures(model, feature_identity),
                            scorer, store, progress, model=model, phase=phase, replica=replica,
                            label=condition, seed=trajectory_seed(phase, replica), total=TOTAL,
                            resolution=(320, 240), initial_evaluations=panels,
                            initial_training_ids=[r["id"] for r in source["train"]])
                        result = runner.run()
                        return {**result, "condition": condition, "shape": shape,
                                "shared_baseline": True}
                    result = unit("trajectory", settings, perform, compact=True)
                    state["completed_trajectories"] = sum(
                        Path(p).name.startswith("trajectory-") for p in state["completed"])
                    progress(force=True)
                    return result

                dev_base = baseline("development", 0)
                developed = []
                for shape in SHAPES:
                    developed.append(trajectory(shape, shape, recipes[shape], "development", 0,
                                                dev_base["evaluations"]))
                    cost = sum(s["active_seconds"] for s in developed)/len(developed)/3600
                    remaining = (5-len(developed)+6)*cost+.5
                    state["forecast"] = {"remaining_hours": [remaining*.85, remaining*1.2],
                        "basis": "Observed complete-path cost, excludes optional retention correction",
                        "mean_trajectory_hours": cost}
                    progress(force=True)
                preliminary = choose(developed)
                if correction_required(state, preliminary, elapsed()/3600):
                    old = Recipe(**preliminary["selected_recipe"])
                    chosen = next(r for r in preliminary["candidates"]
                                  if r["unit_path"] == preliminary["selected_unit"])
                    corrected = replace(old, ridge=.2 if chosen["retention_gap"] < 0 else .05)
                    decision = {"reason": "One targeted development retention correction",
                        "shape": preliminary["selected_shape"], "retention_gap": chosen["retention_gap"],
                        "old_ridge": old.ridge, "new_ridge": corrected.ridge}
                    if decision not in state["decisions"]:
                        state["decisions"].append(decision)
                    state["correction_run"] = True
                    progress(force=True)
                    developed.append(trajectory(preliminary["selected_shape"], preliminary["selected_shape"],
                        corrected, "development", 0, dev_base["evaluations"], variant="retention-correction"))

                def selection(store):
                    selected = choose(developed)
                    mean = sum(s["active_seconds"] for s in developed)/len(developed)/3600
                    available = 23.-elapsed()/3600
                    count = 2 if 6*mean*1.15+.5 <= available else 1
                    note = {"reason": "Fresh scope fixed before fresh outcomes",
                            "assessment_replicas": count, "available_hours": available,
                            "observed_trajectory_hours": mean}
                    state["decisions"].append(note)
                    store.checkpoint({**selected, **note})
                    return {**selected, **note}

                selected = unit("selection", {}, selection)
                state["assessment_replicas"] = selected["assessment_replicas"]
                state["selection"] = selected
                if stage == "development":
                    state["status"] = "development_complete"
                    progress(force=True, final=True)
                    report()
                    return {"status": state["status"], "selected": selected}
                shape = selected["selected_shape"]
                selected_recipe = Recipe(**selected["selected_recipe"])
                fresh = []
                for replica in range(state["assessment_replicas"]):
                    panels = baseline("assessment", replica)["evaluations"]
                    candidates = [("R", "R", recipes["R"]), (shape, shape, selected_recipe),
                                  ("F-off", shape, replace(selected_recipe, fd_strength=0.))]
                    if replica % 2:
                        candidates.reverse()
                    for condition, adapted, recipe in candidates:
                        fresh.append(trajectory(condition, adapted, recipe, "assessment", replica, panels))

                def audit(store):
                    from .storage import load_compact_state
                    initial_ids = {r["id"] for r in source["train"]}
                    counts = []
                    for result in developed+fresh:
                        runtime = load_compact_state(result["unit_path"])
                        retired = runtime["retired_ids"]
                        replay_ids = [r["id"] for r in runtime["replay"]]
                        if (len(retired) != len(set(retired)) or set(retired)&set(replay_ids)
                                or initial_ids & (set(retired)|set(replay_ids))):
                            raise ValueError("retirement/admission integrity failure")
                        if result["n"] < TOTAL or len(result["evaluations"]) != 10:
                            raise ValueError("incomplete trajectory cannot pass audit")
                        for environment in ("initial_A", "final_A"):
                            endpoint(result, environment)
                        counts.append({"condition": result["settings"]["condition"],
                            "phase": result["settings"]["phase"], "n": result["n"],
                            "eligible": len(retired)+len(replay_ids), "retired": len(retired)})
                        progress()
                    if sha256_file(PROJECT/"mathematical_overview.ipynb") != identity["theory_sha256"]:
                        raise ValueError("theory notebook changed")
                    return {"passed": True, "counts": counts, "source_receipts": source["receipts"],
                            "assessment_replicas": state["assessment_replicas"],
                            "completed_trajectories": len(developed)+len(fresh),
                            "theory_unchanged": True}

                unit("final_audit", {}, audit)
                state["status"] = "completed"
                progress(force=True, final=True)
                result = {"status": "completed", "version": VERSION, "charged_seconds": elapsed(),
                          "selected_shape": shape, "assessment_replicas": state["assessment_replicas"],
                          "completed_trajectories": len(developed)+len(fresh)}
                parent.complete(result)
                report()
                return result
            except (InterruptedError, TimeoutError) as exc:
                state["status"] = "paused" if isinstance(exc, InterruptedError) else "allocation_limited"
                state["message"] = str(exc)
                progress(force=True, final=True)
                report()
                return {"status": state["status"], "reason": str(exc)}
            except Exception as exc:
                state["status"], state["error"] = "failed", f"{type(exc).__name__}: {exc}"
                progress(force=True, final=True)
                report()
                raise
    finally:
        stop.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "status", "report", "stop"), default="run")
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--support-seconds", type=float, default=0.)
    parser.add_argument("--stage", choices=("software", "resource", "development", "all"), default="all")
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
        print(canonical_json(run(args.root, source_root=args.source_root,
            model_path=args.model_path, offline=args.offline, resume=args.resume,
            stage=args.stage, support_seconds=args.support_seconds)), flush=True)
