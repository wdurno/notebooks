"""Fourteen-hour Fix 9 campaign; all scientific units seal independently."""

import argparse
import copy
from dataclasses import asdict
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
from numerical_experiment.picar.storage import RunStore, FrameStore, _atomic_bytes
from numerical_experiment.picar_head_awac.campaign import scalar_state
from numerical_experiment.picar_head_rank.reuse import receipt
from numerical_experiment.picar_head_awac.learner import Learner, Recipe
from numerical_experiment.picar_head_awac.model import Heads, FrozenFeatures
from numerical_experiment.picar_coaching.initialization import representation_parameters, restore_representation
from . import VERSION
from .config import PROJECT, OUTPUT, NOTEBOOK, TOTAL, COLLECTION, MAX_HOURS, seed, fingerprints
from .data import load_state


def run(root=OUTPUT, *, model_path=None, offline=False, resume=False, stage="all", support_seconds=0., prior_attempt=None):
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT/"cache/matplotlib"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(2)
    root = Path(root).resolve()
    previous = root/"orchestration/config.json"
    if resume and previous.exists() and model_path is None:
        model_path = json.loads(previous.read_text()).get("model_path")
    if resume and previous.exists() and prior_attempt is None:
        prior_attempt = json.loads(previous.read_text()).get("prior_attempt", {}).get("root")
    if resume and (root/"orchestration/COMPLETED").exists():
        return json.loads((root/"orchestration/summary.json").read_text())
    source = PROJECT/"cache/numerical_experiment/picar/phase3/coaching-fix8-v5/orchestration"
    recipe = Recipe(**json.loads((source/"config.json").read_text())["recipe"])
    prior = {}
    if prior_attempt is not None:
        path = Path(prior_attempt).resolve()
        old = json.loads((path/"progress.json").read_text())
        if path == root or old["status"] == "running":
            raise ValueError("prior attempt must be a distinct stopped campaign")
        prior = {"root": str(path), "charged_seconds": old["charged_seconds"],
                 "support_seconds": old.get("support_seconds", 0.),
                 "progress_sha256": sha256_file(path/"progress.json")}
    identity = {"schema_version": 1, "version": VERSION, "sources": fingerprints(),
        "historical_recipe_receipt": receipt(source), "recipe": asdict(recipe), "prior_attempt": prior,
        "model_path": str(Path(model_path).resolve()) if model_path else None,
        "theory_sha256": sha256_file(PROJECT/"mathematical_overview.ipynb"),
        "protocol": {"collection_usable": COLLECTION, "online_intervals": TOTAL, "max_hours": MAX_HOURS,
            "hidden_sizes": [64, 128], "spatial_grid": [2, 3], "context_length": 4,
            "preparation_hours": 6., "learning_hours": 7., "closeout_hours": 1.,
            "initial_equal_weights": True, "old_histories_reused": False,
            "seeds": {name: seed(name) for name in ("collection", "split", "trajectory:0", "trajectory:1", "fit_order")}}}
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root/"orchestration", identity, resume=resume, checkpoint_policy="journal-v1",
                      reserve_bytes=20_000_000_000) as parent:
            history = root/"history.ipynb"
            if not history.exists():
                _atomic_bytes(history, NOTEBOOK.read_bytes())
            state = parent.load_checkpoint(trusted=True) or {"charged_seconds": prior.get("charged_seconds", 0.), "support_total": prior.get("support_seconds", 0.),
                "completed": [], "completed_trajectories": 0, "unit_charges": {}, "decisions": []}
            state["charged_seconds"] += max(0., support_seconds-state["support_total"])
            state["support_total"] = max(support_seconds, state["support_total"])
            began, base = time.monotonic(), state["charged_seconds"]
            active, active_began, active_prior = None, None, 0.
            label, last_save, last_report = "software", 0., 0.
            state["status"] = "running"

            def elapsed():
                return base+time.monotonic()-began

            def progress(force=False, final=False):
                nonlocal last_save, last_report
                now = time.monotonic()
                if force or now-last_save >= 30 or stop.check():
                    if active is not None and active_began is not None:
                        state["unit_charges"][str(active)] = active_prior+now-active_began
                    child = json.loads((active/"progress.json").read_text()) if active and (active/"progress.json").exists() else {}
                    row = {"schema_version": 1, "version": VERSION, "stage": label, "status": state["status"],
                        "charged_seconds": elapsed(), "max_hours": MAX_HOURS,
                        "support_seconds": state["support_total"], "completed_units": len(state["completed"]),
                        "completed_trajectories": state["completed_trajectories"], "active_progress": child,
                        "active_unit": str(active) if active else None,
                        "forecast": state.get("forecast", {"remaining_hours": [10., 14.]}), "decisions": state["decisions"]}
                    state["charged_seconds"] = elapsed()+(0 if final else 30)
                    parent.checkpoint(state, progress=row)
                    _atomic_bytes(root/"progress.json", (canonical_json(row)+"\n").encode())
                    last_save = now
                if force or now-last_report >= 600:
                    from .report import build_notebook
                    build_notebook(root, NOTEBOOK, base_notebook=history)
                    last_report = now
                if not final:
                    if stop.check():
                        raise InterruptedError("Fix 9 saved; resume with --clear-stop")
                    if elapsed() >= 13*3600:
                        raise TimeoutError("Fix 9 closing reserve reached")
                    if not state.get("learning_admitted") and elapsed() >= 6*3600:
                        raise TimeoutError("Fix 9 preparation allowance reached; learning allocation protected")

            def check():
                progress()

            def unit(operation, settings, callback):
                nonlocal active, active_began, active_prior, label
                label = operation
                config = {**identity, "operation": operation, "settings": settings}
                suffix = hashlib.sha256(canonical_json(config).encode()).hexdigest()[:12]
                active = root/"units"/(operation+"-"+suffix)
                with RunStore(active, config, resume=resume, checkpoint_policy="journal-v1",
                              reserve_bytes=20_000_000_000) as store:
                    if store.completed:
                        result = json.loads((active/"summary.json").read_text())
                    else:
                        active_began, active_prior = time.monotonic(), state["unit_charges"].get(str(active), 0.)
                        progress(force=True)
                        result = callback(store)
                        if fingerprints() != identity["sources"]:
                            raise ValueError("scientific sources changed; preserve this attempt and use a new identity")
                        result = scalar_state({**result, "schema_version": 1, "version": VERSION,
                            "operation": operation, "settings": settings, "unit_path": str(active),
                            "active_seconds": active_prior+time.monotonic()-active_began})
                        if store._current is None:
                            store.checkpoint({"stage": "done"})
                        store.complete(result)
                if str(active) not in state["completed"]:
                    state["completed"].append(str(active))
                print(canonical_json({"operation": operation, "settings": settings, "status": "completed", "unit": str(active)}), flush=True)
                active, active_began = None, None
                progress(force=True)
                return result

            def software(store):
                tests = sorted((PROJECT/"test/unit").glob("test_picar_spatial_*.py"))
                tests += [PROJECT/"test/unit"/name for name in ("test_picar_timely_session.py",
                    "test_picar_timely_guidance.py", "test_picar_head_awac_math.py", "test_picar_head_awac_resume.py")]
                result = subprocess.run([sys.executable, "-m", "pytest", "-q", *map(str, tests)],
                    capture_output=True, text=True, timeout=600, env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                store._write_root("pytest.txt", (result.stdout+result.stderr).encode())
                if result.returncode:
                    raise RuntimeError(result.stdout+result.stderr)
                with tarfile.open(store.root/"sources.tar.gz", "w:gz") as archive:
                    for name in identity["sources"]:
                        archive.add(PROJECT/name, arcname=name)
                return {"passed": True, "tests": result.stdout.strip().splitlines()[-1]}

            def learner(hidden=64, heads_state=None, component="development"):
                heads = Heads(hidden=hidden, seed=seed("heads"))
                if heads_state is not None:
                    heads.load_state_dict(heads_state)
                return Learner(heads, recipe, seed(component), "td_fd")

            try:
                check_storage(PROJECT/"cache/numerical_experiment/picar", quota_bytes=500_000_000_000, reserve_bytes=20_000_000_000)
                unit("software", {}, software)
                if stage == "software":
                    state["status"] = "software_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                from .geometry import geometry_audit
                unit("geometry", {}, lambda store: geometry_audit(store, check))
                if stage == "geometry":
                    state["status"] = "geometry_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA required")
                from numerical_experiment.picar.models import load_qwen_model
                from numerical_experiment.picar_reward_repair.config import MODEL_SEED, DEFAULT_REFERENCES
                from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
                from numerical_experiment.picar_initialization_repair.execution import collection_summary
                from .model import SpatialEncoder, SpatialStudent, FixedSizeScorer
                from .resource import profile, set_pixels
                from .trajectory import SpatialTrajectory, evaluate
                from .data import split_records, semantic_features, head_features, collection_timings
                from .numerics import distill, fit_critics, initial_fisher
                label = "loading frozen Qwen"
                progress(force=True)
                tick = time.monotonic()
                raw = load_qwen_model(**({"model_path": model_path} if model_path else {}),
                    local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
                    hidden_size=64, context_length=4, return_bins=161, min_pixels=56*56,
                    max_pixels=76800, max_tokens=2048).eval().requires_grad_(False)
                model_load_seconds = time.monotonic()-tick
                encoder = SpatialEncoder(raw.encoder).eval()
                del raw
                resource = unit("resource", {}, lambda store: {**profile(encoder, recipe, store, check),
                    "model_load_seconds": model_load_seconds})
                state["forecast"] = {"remaining_hours": resource["remaining_forecast_hours"],
                    "basis": "Measured feature/head costs; live scored episodes refine the remaining forecast"}
                resolution = tuple(resource["selected_resolution"])
                set_pixels(encoder, resolution[0]*resolution[1])
                model = SpatialStudent(encoder, 64)
                references = load_references(DEFAULT_REFERENCES, root/"reference_bundle")
                scorer = FixedSizeScorer(WidthScorer(encoder.base, references, root/"score_cache"))
                for index in range(2):
                    def diagnostic(store, index=index):
                        runner = SpatialTrajectory(learner(), None, scorer, store, check, model=model,
                            condition="G", phase="initialization", collection=True,
                            seed=seed(f"teacher-diagnostic:{index}"), total=1, resolution=resolution)
                        result = runner.run()
                        return {**collection_summary(result, runner.s), "diagnostic_only": True,
                                "live_timings": collection_timings(runner.s)}
                    unit("teacher_diagnostic", {"index": index}, diagnostic)
                if stage == "resource":
                    state["status"] = "resource_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}

                def collect(store):
                    runner = SpatialTrajectory(learner(), None, scorer, store, check, model=model,
                        condition="G", phase="initialization", collection=True,
                        seed=seed("collection"), total=COLLECTION, resolution=resolution)
                    result = runner.run()
                    return {**collection_summary(result, runner.s), "live_timings": collection_timings(runner.s)}
                collected_unit = unit("collection", {}, collect)
                records = split_records(load_state(collected_unit["unit_path"])["initial_records"])
                frames = FrameStore(Path(collected_unit["unit_path"])/"frames", readonly=True)
                semantic_unit = unit("semantic_features", {}, lambda store: semantic_features(model, records, frames, store, check))
                semantic = load_state(semantic_unit["unit_path"])["records"]
                candidates = []
                panels = [{"environment": env, "seeds": [seed(f"development:{env}:{i}") for i in range(4)]}
                          for env in ("initial_A", "final_A")]
                for hidden in (64, 128):
                    model = SpatialStudent(encoder, hidden)
                    fitted_unit = unit("distillation", {"hidden_size": hidden},
                        lambda store: distill(model, semantic, store, check))
                    fitted = load_state(fitted_unit["unit_path"])
                    seen_epochs = set()
                    for criterion, choice in fitted["best"].items():
                        if choice["epoch"] in seen_epochs:
                            continue
                        seen_epochs.add(choice["epoch"])
                        restore_representation(model, choice["parameters"])
                        heads = Heads(hidden=hidden, seed=seed("heads"))
                        with torch.no_grad():
                            heads.actor.ltm.weight.copy_(model.action_head.ltm.weight)
                            heads.actor.ltm.bias.copy_(model.action_head.ltm.bias)
                        development = unit("development", {"hidden_size": hidden, "criterion": criterion,
                            "epoch": choice["epoch"]}, lambda store: evaluate(model,
                                learner(hidden, heads.state_dict()), scorer, store, check, panels=panels, resolution=resolution))
                        episodes = [ep for panel in development["evaluations"] for ep in panel["episodes"]]
                        candidates.append({"hidden_size": hidden, "criterion": criterion, "epoch": choice["epoch"],
                            "mean_return": sum(ep["task_return"] for ep in episodes)/len(episodes),
                            "successes": sum(ep["success"] for ep in episodes), "episodes": len(episodes),
                            "validation_kl": choice["curve"]["validation_kl"], "fit_unit": fitted_unit["unit_path"]})
                chosen = sorted(candidates, key=lambda c: (-round(c["mean_return"], 10), c["hidden_size"], c["validation_kl"]))[0]

                def selection(store):
                    selected_fit = load_state(chosen["fit_unit"])
                    parameters = selected_fit["best"][chosen["criterion"]]["parameters"]
                    store.checkpoint({"parameters": parameters, "selected": chosen})
                    return {**chosen, "candidates": candidates, "old_data_used": False,
                            "reason": "Predeclared development return selection, smaller-size tie break"}
                selected = unit("selection", {}, selection)
                hidden = selected["hidden_size"]
                model = SpatialStudent(encoder, hidden)
                restore_representation(model, load_state(selected["unit_path"])["parameters"])
                prepared_unit = unit("features", {}, lambda store: head_features(model, semantic, store, check))
                prepared = load_state(prepared_unit["unit_path"])
                critics_unit = unit("initial_fit", {}, lambda store: fit_critics(prepared, store, check, hidden))
                fitted = load_state(critics_unit["unit_path"])
                archive_unit = unit("initial_archive", {}, lambda store: initial_fisher(fitted, prepared["train"], recipe, store, check, hidden))
                initialized = load_state(archive_unit["unit_path"])["learner"]
                state["decisions"] = [selected]
                state["forecast"] = {"remaining_hours": [5.5, 7.]}
                if stage == "initialization":
                    state["status"] = "initialization_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                state["learning_admitted"] = state.get("learning_admitted", elapsed())
                paths, initial_panels = [], None
                for index in range(2):
                    def trajectory(store, index=index):
                        from numerical_experiment.picar_head_awac.archive import Archive
                        live = learner(hidden, fitted["selected_heads"], component=f"trajectory:{index}")
                        live.archive = Archive.from_state_dict(initialized["archive"], device="cpu")
                        runner = SpatialTrajectory(live, FrozenFeatures(model, selected["unit_path"]), scorer,
                            store, check, model=model, condition="G", phase="assessment", total=TOTAL,
                            seed=seed(f"trajectory:{index}"), resolution=resolution,
                            initial_training_ids=[r["id"] for r in prepared["train"]])
                        if initial_panels is not None and not runner.s["evaluations"]:
                            runner.s["evaluations"] = copy.deepcopy(initial_panels)
                            runner.s["stage"] = "collect"
                        return runner.run()
                    result = unit("trajectory", {"index": index, "seed": seed(f"trajectory:{index}")}, trajectory)
                    paths.append(result)
                    initial_panels = copy.deepcopy([p for p in result["evaluations"] if p["n"] == 0])
                    for panel in initial_panels:
                        for episode in panel["episodes"]:
                            episode["reused_from_unit"] = result["unit_path"]
                            for video in episode.get("videos", []):
                                if isinstance(video, dict) and not Path(video["path"]).is_absolute():
                                    video["path"] = str(Path(result["unit_path"])/video["path"])
                    state["completed_trajectories"] = index+1
                    progress(force=True)

                def audit(store):
                    for path in paths:
                        runtime = load_state(path["unit_path"])
                        ids = runtime["retired_ids"]
                        if len(ids) != len(set(ids)) or len(path["evaluations"]) != 10:
                            raise ValueError("retirement/evaluation integrity failure")
                        if set(ids) & {r["id"] for r in prepared["train"]}:
                            raise ValueError("initialization data inserted twice")
                    if sha256_file(PROJECT/"mathematical_overview.ipynb") != identity["theory_sha256"]:
                        raise ValueError("theory notebook changed")
                    return {"passed": True, "completed_trajectories": 2, "theory_unchanged": True,
                            "receipts": [receipt(path) for path in state["completed"]]}
                unit("audit", {}, audit)
                state["status"] = "completed"
                progress(force=True, final=True)
                result = {"status": "completed", "version": VERSION, "charged_seconds": elapsed(),
                          "selected": selected, "completed_trajectories": 2}
                parent.complete(result)
                return result
            except (InterruptedError, TimeoutError) as exc:
                state["status"] = "paused" if isinstance(exc, InterruptedError) else "allocation_limited"
                state["message"] = str(exc)
                progress(force=True, final=True)
                return {"status": state["status"], "reason": str(exc)}
            except Exception as exc:
                state["status"], state["error"] = "failed", type(exc).__name__+": "+str(exc)
                progress(force=True, final=True)
                raise
    finally:
        stop.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "status", "report", "stop"), default="run")
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--stage", choices=("software", "geometry", "resource", "initialization", "all"), default="all")
    parser.add_argument("--support-seconds", type=float, default=0.)
    parser.add_argument("--prior-attempt", type=Path)
    args = parser.parse_args()
    if args.command == "stop":
        args.root.mkdir(parents=True, exist_ok=True)
        _atomic_bytes(args.root/"STOP", b"stop requested\n")
        return
    if args.command == "status":
        print((args.root/"progress.json").read_text())
        return
    if args.command == "report":
        from .report import build_notebook
        build_notebook(args.root, NOTEBOOK, base_notebook=args.root/"history.ipynb")
        return
    if args.clear_stop:
        (args.root/"STOP").unlink(missing_ok=True)
    print(canonical_json(run(args.root, model_path=args.model_path, offline=args.offline,
        resume=args.resume, stage=args.stage, support_seconds=args.support_seconds, prior_attempt=args.prior_attempt)))


if __name__ == "__main__":
    main()
