"""Eighteen-hour, transactionally resumable Fix10 initialization campaign."""

import argparse
import copy
from dataclasses import asdict
import hashlib
import io
import json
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
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_head_awac.model import Heads, FrozenFeatures
from numerical_experiment.picar_coaching.initialization import restore_representation, representation_parameters
from numerical_experiment.picar_spatial_student.data import load_state, split_records as old_split
from . import VERSION
from .config import PROJECT, SOURCE, OUTPUT, NOTEBOOK, TOTAL, USABLE, TRAIN_MINIMUM, MAX_HOURS, seed, fingerprints
from .learner import Learner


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
    old_collection = SOURCE/"units/collection-b7580b6db8a5"
    old_config = json.loads((old_collection/"config.json").read_text())
    recipe = Recipe(**old_config["recipe"])
    if recipe.rank != 64 or recipe.steps != 3 or recipe.capacity != 256:
        raise ValueError("inherited calibrated recipe differs from Fix10 contract")
    reuse = receipt(old_collection)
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
        "recipe": asdict(recipe), "reused_collection": reuse, "prior_attempt": prior,
        "model_path": str(Path(model_path).resolve()) if model_path else None,
        "theory_sha256": sha256_file(PROJECT/"mathematical_overview.ipynb"),
        "protocol": {"usable": USABLE, "training_minimum": TRAIN_MINIMUM, "hidden_size": 128,
            "ewc_rank": 64, "online_intervals": TOTAL, "streams": 1, "scales": [1, 2, 4],
            "context_length": 4, "max_hours": MAX_HOURS, "feature_source": "vision_tokens_and_canonical_prefill",
            "seeds": {n: seed(n) for n in ("collection", "split", "student", "trajectory", "order")}}}
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root/"orchestration", identity, resume=resume, checkpoint_policy="journal-v1",
                      reserve_bytes=20_000_000_000) as parent:
            history = root/"history.ipynb"
            if not history.exists():
                _atomic_bytes(history, NOTEBOOK.read_bytes())
            state = parent.load_checkpoint(trusted=True) or {"charged_seconds": prior.get("charged_seconds", 0.),
                "support_total": prior.get("support_seconds", 0.),
                "completed": [], "completed_trajectories": 0, "unit_charges": {},
                "decisions": ([{"reason": "V1 resource pilot rejected float32 storage roundoff under float64 tolerances before collection. V2 repairs the precision boundary; all prior work remains charged."}] if prior else [])}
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
                    # Keep campaign heartbeat small; child summaries retain episode details.
                    child = {k: v for k, v in child.items() if k not in {"latest_episode", "curves"}}
                    row = {"schema_version": 1, "version": VERSION, "stage": label, "status": state["status"],
                        "charged_seconds": elapsed(), "max_hours": MAX_HOURS, "support_seconds": state["support_total"],
                        "completed_units": len(state["completed"]), "completed_trajectories": state["completed_trajectories"],
                        "active_progress": child, "active_unit": str(active) if active else None,
                        "forecast": state.get("forecast", {"remaining_hours": [10., 16.5]}), "decisions": state["decisions"]}
                    if "message" in state:
                        row["message"] = state["message"]
                    if "error" in state:
                        row["error"] = state["error"]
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
                        raise InterruptedError("Fix10 checkpointed; resume with --clear-stop")
                    if elapsed() >= 17.25*3600:
                        raise TimeoutError("Fix10 protected closing reserve reached")
                    if not state.get("learning_admitted") and elapsed() >= 13.75*3600:
                        raise TimeoutError("Fix10 preparation allowance reached; online time protected")

            def check():
                progress()

            def unit(operation, settings, callback):
                nonlocal active, active_began, active_prior, label
                label = operation
                config = {**identity, "operation": operation, "settings": settings}
                suffix = hashlib.sha256(canonical_json(config).encode()).hexdigest()[:12]
                active = root/"units"/(operation+"-"+suffix)
                with RunStore(active, config, resume=resume, checkpoint_policy="journal-v1", reserve_bytes=20_000_000_000) as store:
                    if store.completed:
                        result = json.loads((active/"summary.json").read_text())
                    else:
                        active_began, active_prior = time.monotonic(), state["unit_charges"].get(str(active), 0.)
                        progress(force=True)
                        result = callback(store)
                        if fingerprints() != identity["sources"]:
                            raise ValueError("scientific sources changed; version the producer and affected units")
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

            def learner(heads_state=None, component="development"):
                heads = Heads(hidden=128, seed=seed("heads"))
                if heads_state is not None:
                    heads.load_state_dict(heads_state)
                return Learner(heads, recipe, seed(component), "td_fd")

            def software(store):
                tests = sorted((PROJECT/"test/unit").glob("test_picar_alignment_*.py"))
                tests += [PROJECT/"test/unit"/n for n in ("test_picar_timely_session.py", "test_picar_head_awac_math.py", "test_picar_head_awac_resume.py")]
                result = subprocess.run([sys.executable, "-m", "pytest", "-q", *map(str, tests)], capture_output=True,
                    text=True, timeout=600, env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                store._write_root("pytest.txt", (result.stdout+result.stderr).encode())
                if result.returncode:
                    raise RuntimeError(result.stdout+result.stderr)
                with tarfile.open(store.root/"sources.tar.gz", "w:gz") as archive:
                    for name in identity["sources"]:
                        archive.add(PROJECT/name, arcname=name)
                return {"passed": True, "tests": result.stdout.strip().splitlines()[-1]}

            def reuse_data(store):
                for name, digest in old_config["sources"].items():
                    if (PROJECT/name).exists() and sha256_file(PROJECT/name) != digest:
                        raise ValueError("reused teacher/geometry code changed: "+name)
                records = old_split(load_state(old_collection)["initial_records"])
                if len(records) != 1028 or sum(not r["validation"] for r in records) != 807:
                    raise ValueError("original collection count or episode assignments changed")
                store.checkpoint({"records": records, "source": str(old_collection)})
                return {"unique_histories": len(records), "train_count": 807, "validation_count": 221,
                        "source_receipt": reuse, "fixed_initial_A": True, "old_parameters_reused": False}

            def numerical(store):
                from numerical_experiment.picar_head_rank.reuse import verify_file
                path = PROJECT/"cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v1/support/numerical-reproducer.json"
                proof = json.loads(path.read_text())
                source = PROJECT/proof["source"]["unit"]
                current = json.loads((source/"CURRENT.json").read_text())
                if current != proof["source"]["current"]:
                    raise ValueError("saved numerical reproducer source changed")
                saved = source/"transactions"/current["commit_id"]/"state.pt"
                verify_file(saved, proof["source"]["state_seal"])
                runtime = torch.load(io.BytesIO(saved.read_bytes()), weights_only=False, map_location="cpu")
                disposable = learner()
                disposable.load_state_dict(runtime["learner"])
                before = disposable.retired
                diagnostic = disposable.retire(runtime["replay"][0])
                if disposable.retired != before+1 or not torch.isfinite(disposable.archive.diagonal).all():
                    raise ValueError("saved retirement did not complete safely with final repair")
                store.checkpoint({"historical_proof": proof, "repaired": diagnostic})
                return {"passed": True, "historical_failure_reproduced": True, "source_unchanged": True,
                    "source_proof_sha256": sha256_file(path), "final_source_sha256": sha256_file(PROJECT/"numerical_experiment/picar_alignment_coverage/archive.py"),
                    "backend": "cpu_float64_qr_core_svd", "precision": "float64", "diagnostics": diagnostic,
                    "new_observations": 0, "retirement_on_disposable_copy": True}

            try:
                check_storage(PROJECT/"cache/numerical_experiment/picar", quota_bytes=500_000_000_000, reserve_bytes=20_000_000_000)
                unit("software", {}, software)
                unit("numerical", {}, numerical)
                reused_unit = unit("reuse", {}, reuse_data)
                reused = load_state(reused_unit["unit_path"])["records"]
                if stage == "software":
                    state["status"] = "software_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA required for Fix10")
                from numerical_experiment.picar.models import load_qwen_model
                from numerical_experiment.picar_reward_repair.config import MODEL_SEED, DEFAULT_REFERENCES
                from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
                from numerical_experiment.picar_initialization_repair.execution import collection_summary
                from numerical_experiment.picar_spatial_student.model import FixedSizeScorer
                from numerical_experiment.picar_spatial_student.data import collection_timings
                from .model import CoverageEncoder, CoverageStudent
                from .resource import profile
                from .trajectory import CoverageTrajectory
                from .data import split_new, JoinedFrames, prepare_features, TensorRows, nested, head_features
                from .numerics import distill, fit_critics, initial_fisher
                label = "loading frozen Qwen"
                progress(force=True)
                tick = time.monotonic()
                raw = load_qwen_model(**({"model_path": model_path} if model_path else {}), local_files_only=offline,
                    seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1, hidden_size=128,
                    context_length=4, return_bins=161, min_pixels=56*56, max_pixels=76800, max_tokens=2048).eval().requires_grad_(False)
                encoder = CoverageEncoder(raw.encoder).eval()
                del raw
                model_load_seconds = time.monotonic()-tick
                resource = unit("resource", {}, lambda store: {**profile(encoder, recipe, store, check),
                    "model_load_seconds": model_load_seconds})
                state["forecast"] = {"remaining_hours": resource["remaining_forecast_hours"], "basis": "Actual new feature and full-token fitting pilot; scored collection refines remaining time"}
                if stage == "resource":
                    state["status"] = "resource_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                model = CoverageStudent(encoder)
                references = load_references(DEFAULT_REFERENCES, root/"reference_bundle")
                scorer = FixedSizeScorer(WidthScorer(encoder.base, references, root/"score_cache"))

                def collect(store):
                    runner = CoverageTrajectory(learner(), None, scorer, store, check, model=model,
                        condition="G", phase="initialization", collection=True, seed=seed("collection"),
                        total=USABLE-len(reused), training_minimum=TRAIN_MINIMUM-807, resolution=(320, 240))
                    result = runner.run()
                    return {**collection_summary(result, runner.s), "live_timings": collection_timings(runner.s)}

                collected_unit = unit("collection", {}, collect)
                added = split_new(load_state(collected_unit["unit_path"])["initial_records"])
                records = reused+added
                frames = JoinedFrames([old_collection, collected_unit["unit_path"]])
                raw_unit = unit("features_raw", {}, lambda store: prepare_features(encoder, records, frames, store, check))
                semantic = load_state(raw_unit["unit_path"])["records"]
                tensors = TensorRows(Path(raw_unit["unit_path"])/"tensors")
                fits = []
                for scale in (1, 2, 4):
                    model = CoverageStudent(encoder).representation_to("cuda")
                    subset = nested(semantic, scale)
                    fitted_unit = unit("distillation", {"scale": scale, "hidden_size": 128},
                        lambda store: distill(model, subset, tensors, store, check))
                    fits.append(fitted_unit)
                    model.representation_to("cpu")
                accepted_fit = fits[-1]
                fitted = load_state(accepted_fit["unit_path"])
                choice = fitted["best"]["kl"]
                model = CoverageStudent(encoder)
                restore_representation(model, choice["parameters"])

                def selection(store):
                    store.checkpoint({"parameters": choice["parameters"], "selected": {"scale": 4, "epoch": choice["epoch"]}})
                    return {"scale": 4, "hidden_size": 128, "epoch": choice["epoch"],
                            "validation_kl": choice["value"], "fit_unit": accepted_fit["unit_path"],
                            "reason": "Predeclared fourfold initialization; minimum validation KL"}

                selected = unit("selection", {}, selection)
                prepared_unit = unit("features", {}, lambda store: head_features(model, semantic, tensors, store, check))
                prepared = load_state(prepared_unit["unit_path"])
                critics_unit = unit("initial_fit", {}, lambda store: fit_critics(prepared, store, check))
                critics = load_state(critics_unit["unit_path"])

                def development(store):
                    from numerical_experiment.picar_coaching.trajectory import episode_summary
                    runner = CoverageTrajectory(learner(critics["selected_heads"]), FrozenFeatures(model, selected["unit_path"]),
                        scorer, store, check, model=model, condition="G", phase="development", seed=seed("development"), total=1)
                    for i in range(len(runner.s["episodes"]), 8):
                        runner.episode(seed(f"development:{i}"), environment="initial_A")
                        runner.label()
                        episode = runner.s["current"]
                        runner.finish_episode()
                        runner.s["episodes"].append(episode_summary(episode))
                        runner.save()
                    runner.s["stage"] = "done"
                    runner.save()
                    return {"episodes": runner.s["episodes"], "learning": False, "new_training_observations": 0}

                unit("development", {}, development)
                archive_unit = unit("initial_archive", {}, lambda store: initial_fisher(critics, prepared["train"], recipe, store, check))
                initialized = load_state(archive_unit["unit_path"])["learner"]
                decision = {"scale": 4, "hidden_size": 128, "epoch": choice["epoch"],
                    "validation_kl": choice["value"], "reason": "Accepted the predeclared 4x initialization at minimum validation KL."}
                if decision not in state["decisions"]:
                    state["decisions"].append(decision)
                state["forecast"] = {"remaining_hours": [2.25, 3.5]}
                if stage == "initialization":
                    state["status"] = "initialization_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                state["learning_admitted"] = state.get("learning_admitted", elapsed())

                def trajectory(store):
                    live = learner(critics["selected_heads"], component="trajectory")
                    live.archive = type(live.archive).from_state_dict(initialized["archive"], device="cpu")
                    runner = CoverageTrajectory(live, FrozenFeatures(model, selected["unit_path"]), scorer, store, check,
                        model=model, condition="G", phase="assessment", total=TOTAL, seed=seed("trajectory"),
                        resolution=(320, 240), initial_training_ids=[r["id"] for r in prepared["train"]])
                    return runner.run()

                result = unit("trajectory", {"index": 0, "seed": seed("trajectory")}, trajectory)
                state["completed_trajectories"] = 1

                def audit(store):
                    runtime = load_state(result["unit_path"])
                    ids = runtime["retired_ids"]
                    if len(ids) != len(set(ids)) or len(result["evaluations"]) != 10:
                        raise ValueError("retirement/evaluation integrity failure")
                    if set(ids) & {r["id"] for r in prepared["train"]}:
                        raise ValueError("initialization observations inserted twice")
                    if sha256_file(PROJECT/"mathematical_overview.ipynb") != identity["theory_sha256"]:
                        raise ValueError("theory notebook changed")
                    return {"passed": True, "completed_trajectories": 1, "theory_unchanged": True,
                            "receipts": [receipt(path) for path in state["completed"]]}

                unit("final_audit", {}, audit)
                state["status"] = "completed"
                progress(force=True, final=True)
                result = {"status": "completed", "version": VERSION, "charged_seconds": elapsed(),
                          "selected": selected, "completed_trajectories": 1}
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
    parser.add_argument("--stage", choices=("software", "resource", "initialization", "all"), default="all")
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
