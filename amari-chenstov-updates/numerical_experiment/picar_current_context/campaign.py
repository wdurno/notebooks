"""Resumable shared-current-context initialization and the approved Fix12 study."""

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
from numerical_experiment.picar.storage import RunStore, JOURNAL_CHECKPOINT_POLICY, _atomic_bytes
from numerical_experiment.picar_head_awac.campaign import scalar_state
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_head_rank.reuse import receipt, load_state
from numerical_experiment.picar_stm_shape.storage import CompactStore, load_compact_state
from numerical_experiment.picar_stm_shape.metrics import choose, endpoint
from numerical_experiment.picar_stm_shape.model import create_learner
from numerical_experiment.picar_action_delivery.campaign import fresh_budget
from . import VERSION
from .config import (PROJECT, SOURCE, PRIOR, OUTPUT, NOTEBOOK, TOTAL, MAX_HOURS,
                     SHAPES, seed, trajectory_seed, fingerprints)
from .reuse import initialization_inputs, assemble_source, prior_charge


def run(root=OUTPUT, *, source_root=SOURCE, prior_root=PRIOR, model_path=None,
        offline=False, resume=False, stage="all", support_seconds=0.):
    invocation_started = time.monotonic()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT/"cache/matplotlib"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    torch.set_num_threads(2)
    root, source_root, prior_root = (Path(p).resolve() for p in (root, source_root, prior_root))
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("invalid cumulative implementation/support charge")
    saved_config = root/"orchestration/config.json"
    if resume and saved_config.exists() and model_path is None:
        model_path = json.loads(saved_config.read_text()).get("model_path")
    original, semantic, raw_path, raw_receipt = initialization_inputs(source_root)
    prior = prior_charge(prior_root)
    recipe = Recipe(**original["recipe"])
    identity = {"schema_version": 1, "version": VERSION, "sources": fingerprints(),
        "checkpoint_policy": JOURNAL_CHECKPOINT_POLICY,
        "source_root": str(source_root), "reuse": original["receipts"], "raw_receipt": raw_receipt,
        "prior": prior, "recipe": asdict(recipe),
        "model_path": str(Path(model_path).resolve()) if model_path else None,
        "theory_sha256": sha256_file(PROJECT/"mathematical_overview.ipynb"),
        "protocol": {"total": TOTAL, "max_hours": MAX_HOURS, "initial_train_count": 3361,
            "initial_validation_count": 751, "warm_start": "accepted_fourfold_epoch65",
            "representation": "four_visual_frames_shared_current_context",
            "lstm_state": "reconstructed_four_frame_window", "readiness_episodes": 24,
            "p95_limit_seconds": .95, "assessment_replicas": 2,
            "development_conditions": list(SHAPES), "old_weight_reevaluation": False}}
    if (root/"orchestration/COMPLETED").exists():
        receipt(root/"orchestration")
        if canonical_json(json.loads(saved_config.read_text())) != canonical_json(identity):
            raise ValueError("completed campaign identity differs")
        return json.loads((root/"orchestration/summary.json").read_text())
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root/"orchestration", identity, resume=resume,
                      checkpoint_policy="journal-v1", reserve_bytes=20_000_000_000) as parent:
            history = root/"history.ipynb"
            if not history.exists():
                _atomic_bytes(history, NOTEBOOK.read_bytes())
            state = parent.load_checkpoint(trusted=True) or {
                "charged_seconds": prior["charged_seconds"], "support_seconds": 0.,
                "completed": [], "unit_charges": {}, "decisions": [],
                "assessment_replicas": 2, "completed_trajectories": 0,
                "forecast": {"remaining_hours": [16., 22.], "basis": "Provisional; refit and live-clock pilot pending"}}
            state["charged_seconds"] += max(0., support_seconds-state["support_seconds"])
            state["support_seconds"] = max(support_seconds, state["support_seconds"])
            charged = state["charged_seconds"]
            active = active_started = None
            active_prior, label, last_save = 0., "implementation acceptance", 0.
            state.update(status="running")
            state.pop("error", None)
            state.pop("message", None)

            def elapsed():
                return charged+time.monotonic()-invocation_started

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
                    # An interrupted invocation is conservatively charged at
                    # most one additional heartbeat, never the node's downtime.
                    state["charged_seconds"] = elapsed()+(0. if final else 20.)
                    parent.checkpoint(state, progress=row)
                    _atomic_bytes(root/"progress.json", (canonical_json(row)+"\n").encode())
                    last_save = now
                if not final:
                    if stop.check():
                        raise InterruptedError("Current-context run checkpointed; explicit --clear-stop required")
                    if elapsed() >= (MAX_HOURS-1)*3600:
                        raise TimeoutError("Shared Fix12 closing reserve reached")

            def report():
                try:
                    from .report import build_notebook
                    build_notebook(root, NOTEBOOK, base_notebook=history)
                    (root/"report-error.json").unlink(missing_ok=True)
                except Exception as exc:
                    _atomic_bytes(root/"report-error.json", (canonical_json({"error": f"{type(exc).__name__}: {exc}"})+"\n").encode())
                    print(canonical_json({"report_error": str(exc)}), flush=True)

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
                print(canonical_json({"operation": operation, "settings": settings, "status": "completed", "unit": str(path)}), flush=True)
                progress(force=True)
                report()
                return result

            def finish(status):
                state["status"] = status
                progress(force=True, final=True)
                report()
                return {"status": status, "charged_seconds": elapsed()}

            def software(store):
                tests = sorted((PROJECT/"test/unit").glob("test_picar_current_context_*.py"))
                tests += sorted((PROJECT/"test/unit").glob("test_picar_action_delivery_*.py"))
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

            try:
                check_storage(PROJECT/"cache/numerical_experiment/picar", quota_bytes=500_000_000_000,
                              reserve_bytes=20_000_000_000)
                progress(force=True)
                report()
                unit("software", {}, software)
                if stage == "software":
                    return finish("software_complete")
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is required for fitting and live-clock acceptance")
                from numerical_experiment.picar_alignment_coverage.model import CoverageStudent
                from numerical_experiment.picar_alignment_coverage.numerics import distill, fit_critics, initial_fisher
                from numerical_experiment.picar_alignment_coverage.data import head_features
                from numerical_experiment.picar_coaching.initialization import restore_representation
                from .data import CurrentContextRows
                tensors = CurrentContextRows(raw_path/"tensors")
                # Detached frozen tensors allow fitting without loading Qwen.
                stub = torch.nn.Module()
                stub.hidden_size = tensors.semantic(semantic[0]).shape[-1]
                model = CoverageStudent(stub).representation_to("cuda")
                restore_representation(model, original["parameters"])
                distilled = unit("distillation", {"scale": 4, "warm_start": "epoch65"},
                    lambda s: distill(model, semantic, tensors, s, progress))
                fitted = load_state(distilled["unit_path"])
                accepted = fitted["best"]["kl"]
                restore_representation(model, accepted["parameters"])
                model.eval().requires_grad_(False)

                def selected(s):
                    s.checkpoint({"parameters": accepted["parameters"],
                                  "selected": {"scale": 4, "epoch": accepted["epoch"]}})
                    return {"scale": 4, "epoch": accepted["epoch"], "validation_kl": accepted["value"],
                            "fit_unit": distilled["unit_path"], "old_archive_reused": False,
                            "reason": "Minimum held-out KL after warm-started shared-context refitting"}

                selection = unit("selection", {}, selected)
                features = unit("features", {}, lambda s: head_features(model, semantic, tensors, s, progress))
                prepared = load_state(features["unit_path"])
                model.representation_to("cpu")
                torch.cuda.empty_cache()
                critics = unit("initial_fit", {}, lambda s: fit_critics(prepared, s, progress))
                critic_state = load_state(critics["unit_path"])
                archive = unit("initial_archive", {}, lambda s: initial_fisher(critic_state, prepared["train"], recipe, s, progress))
                archive_state = load_state(archive["unit_path"])
                if archive["diagonal_relative_error"] > 1e-5 or archive["initial_pi_used"]:
                    raise ValueError("uniform initial Fisher check failed")
                source = assemble_source(original, load_state(selection["unit_path"]), prepared,
                    critic_state, archive_state, {k: receipt(v["unit_path"]) for k, v in (
                        ("selection", selection), ("features", features), ("initial_fit", critics), ("initial_archive", archive))})
                if stage == "initialization":
                    return finish("initialization_complete")
                del tensors, fitted, prepared, semantic

                from numerical_experiment.picar.models import load_qwen_model
                from numerical_experiment.picar_reward_repair.config import MODEL_SEED, DEFAULT_REFERENCES
                from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
                from numerical_experiment.picar_spatial_student.model import FixedSizeScorer
                from numerical_experiment.picar_head_awac.model import FrozenFeatures
                from numerical_experiment.picar_action_delivery.weights import install
                from numerical_experiment.picar_action_delivery.vision import VisionGraph
                from numerical_experiment.picar_alignment_coverage.model import canonical_inputs
                from numerical_experiment.picar_action_delivery.parity import source_histories
                from numerical_experiment.picar_action_delivery.trajectory import DeliveryTrajectory
                from .encoder import CurrentContextEncoder
                label = "loading frozen Qwen"
                progress(force=True)
                raw = load_qwen_model(**({"model_path": model_path} if model_path else {}),
                    local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
                    hidden_size=128, context_length=4, return_bins=161,
                    min_pixels=56*56, max_pixels=76800, max_tokens=2048).eval().requires_grad_(False)
                encoder = CurrentContextEncoder(raw.encoder).eval()
                encoder.provenance["frozen_weight_cache"] = install(encoder.base)
                encoder.vision_graph = VisionGraph(encoder.base, canonical_inputs(encoder.base, source_histories(source_root, maximum=1)[0]))
                del raw
                model.encoder = encoder
                references = load_references(DEFAULT_REFERENCES, root/"reference_bundle")
                scorer = FixedSizeScorer(WidthScorer(encoder.base, references, root/"score_cache"))
                feature_identity = source["receipts"]["selection"]["manifest_sha256"]
                from .contract import run as feature_contract
                unit("feature_contract", {}, lambda s: feature_contract(source_root, model, s, progress))
                from .readiness import run as readiness_probe
                ready = unit("readiness", {}, lambda s: readiness_probe(source, model, scorer, s, progress,
                    feature_identity=feature_identity), compact=True)
                state["readiness"] = {k: v for k, v in ready.items() if k != "episode_summaries"}
                if not ready["passed"]:
                    state["message"] = "Shared-current-context runtime failed sustained readiness; no online learning launched"
                    return finish("engineering_review_required")
                state["forecast"] = {"remaining_hours": [14., 20.],
                    "basis": "Refit/readiness completed; full trajectory throughput not measured yet"}
                if stage == "readiness":
                    return finish("readiness_complete")

                def runner(store, shape, cfg, phase, replica, condition, panels=None):
                    live = create_learner(source, shape, cfg, trajectory_seed(phase, replica))
                    return DeliveryTrajectory(live, FrozenFeatures(model, feature_identity), scorer, store,
                        progress, model=model, phase=phase, replica=replica, label=condition,
                        seed=trajectory_seed(phase, replica), total=TOTAL, resolution=(320, 240),
                        initial_evaluations=panels, initial_training_ids=[r["id"] for r in source["train"]])

                def baseline(phase, replica):
                    def perform(s):
                        r = runner(s, "R", replace(recipe, fd_strength=0.), phase, replica, "R")
                        r.evaluate()
                        return {"evaluations": r.s["evaluations"], "learning": False,
                                "new_training_observations": 0, "shared_baseline": True}
                    return unit("baseline", {"phase": phase, "replica": replica}, perform, compact=True)

                def trajectory(condition, shape, cfg, phase, replica, panels, variant="default"):
                    from numerical_experiment.picar_stm_shape.config import STM_COUNTS
                    settings = {"condition": condition, "shape": shape, "phase": phase, "replica": replica,
                        "seed": trajectory_seed(phase, replica), "recipe": asdict(cfg), "variant": variant,
                        "ltm_parameters": 4193, "stm_parameters": STM_COUNTS[shape], "total": TOTAL}
                    def perform(s):
                        r = runner(s, shape, cfg, phase, replica, condition, panels)
                        return {**r.run(), "condition": condition, "shape": shape, "shared_baseline": True}
                    return unit("trajectory", settings, perform, compact=True)

                panel_baseline = baseline("development", 0)
                panels, developed = panel_baseline["evaluations"], []
                for shape in SHAPES:
                    developed.append(trajectory("R" if shape == "R" else shape+"-off", shape,
                        replace(recipe, fd_strength=0.), "development", 0, panels))
                    cost = sum(r["active_seconds"] for r in developed)/len(developed)/3600
                    remaining = (6-len(developed)+6)*cost+.75
                    state["forecast"] = {"remaining_hours": [remaining*.9, remaining*1.2],
                        "basis": "Measured complete shared-context learning trajectory cost", "mean_trajectory_hours": cost}
                    progress(force=True)
                off_selection = choose(developed)
                shape = off_selection["selected_shape"]
                from numerical_experiment.picar_action_delivery.calibration import calibrate
                calibration = unit("calibration", {"selected_shape": shape},
                    lambda s: calibrate(source, recipe, shape, s, progress))
                if not calibration["passed"]:
                    state["message"] = "Training-only FD calibration lacks numerical support"
                    return finish("engineering_review_required")
                fd_recipe = Recipe(**calibration["recipes"][shape])
                fd_results = [trajectory("F", shape, fd_recipe, "development", 0, panels)]
                gap = endpoint(fd_results[0], "initial_A")-off_selection["reference_return"]
                if "correction_run" not in state:
                    state["correction_run"] = False
                    if abs(gap) > 1. and elapsed()/3600 < 10.:
                        strengths = sorted({r["fd_strength"] for r in calibration["candidates"]
                            if r["healthy"] and r.get("median_fd_data_stm_ratio") is not None
                            and r["median_fd_data_stm_ratio"] > 1e-12})
                        adjacent = [v for v in strengths if (v > fd_recipe.fd_strength if gap < 0 else v < fd_recipe.fd_strength)]
                        if adjacent:
                            candidate = min(adjacent, key=lambda v: abs(math.log(v/fd_recipe.fd_strength)))
                            state.update(correction_run=True, correction_strength=candidate)
                            state["decisions"].append({"stage": "development", "reason": "retention mismatch; numerically supported adjacent FD strength",
                                "initial_gap": gap, "fd_strength": candidate})
                    progress(force=True)
                if state["correction_run"]:
                    fd_results.append(trajectory("F", shape, replace(fd_recipe, fd_strength=state["correction_strength"]),
                        "development", 0, panels, variant="retention_correction"))
                reference = next(r for r in developed if r["condition"] == "R")
                fd_selection = choose([reference, *fd_results])

                def select_online(s):
                    selected_off = next(r for r in developed if r["unit_path"] == off_selection["selected_unit"])
                    selected_fd = next(r for r in fd_results if r["unit_path"] == fd_selection["selected_unit"])
                    allocation = fresh_budget(reference, selected_off, selected_fd, panel_baseline,
                                              MAX_HOURS-elapsed()/3600-1.)
                    result = {"off_selection": off_selection, "fd_selection": fd_selection,
                        "selected_shape": shape, "selected_off_recipe": off_selection["selected_recipe"],
                        "selected_fd_recipe": fd_selection["selected_recipe"], **allocation,
                        "allocation_chosen_before_fresh": True,
                        "fresh_seeds": [trajectory_seed("assessment", i) for i in range(allocation["assessment_replicas"])]}
                    s.checkpoint(result)
                    return result

                selected_online = unit("selection_online", {}, select_online)
                state["assessment_replicas"] = selected_online["assessment_replicas"]
                if stage == "development":
                    return finish("development_complete")
                fresh = []
                for replica in range(state["assessment_replicas"]):
                    panels = baseline("assessment", replica)["evaluations"]
                    candidates = [("R", "R", replace(recipe, fd_strength=0.)),
                        ("O", shape, Recipe(**selected_online["selected_off_recipe"])),
                        ("F", shape, Recipe(**selected_online["selected_fd_recipe"]))]
                    if replica % 2:
                        candidates.reverse()
                    for condition, architecture, cfg in candidates:
                        fresh.append(trajectory(condition, architecture, cfg, "assessment", replica, panels))

                def audit(s):
                    counts = []
                    for result in developed+fd_results+fresh:
                        runtime = load_compact_state(result["unit_path"])
                        retired, replay = runtime["retired_ids"], [r["id"] for r in runtime["replay"]]
                        if len(retired) != len(set(retired)) or set(retired)&set(replay):
                            raise ValueError("retirement/admission identity failure")
                        if result["n"] < TOTAL or len(result["evaluations"]) != 10:
                            raise ValueError("incomplete trajectory")
                        counts.append({"condition": result["condition"], "phase": result["phase"],
                                       "n": result["n"], "eligible": len(retired)+len(replay)})
                        progress()
                    if sha256_file(PROJECT/"mathematical_overview.ipynb") != identity["theory_sha256"]:
                        raise ValueError("theory notebook changed")
                    return {"passed": True, "counts": counts, "initialization_refitted": True,
                            "readiness_passed": ready["passed"], "theory_unchanged": True}

                unit("final_audit", {}, audit)
                finish("completed")
                result = {"status": "completed", "version": VERSION, "charged_seconds": elapsed(),
                    "selected_shape": shape, "assessment_replicas": state["assessment_replicas"],
                    "completed_trajectories": len(developed)+len(fd_results)+len(fresh)}
                parent.complete(result)
                report()
                return result
            except (InterruptedError, TimeoutError) as exc:
                state["message"] = str(exc)
                return finish("paused" if isinstance(exc, InterruptedError) else "allocation_limited")
            except Exception as exc:
                from numerical_experiment.picar_action_delivery.trajectory import RuntimeReadinessError
                if isinstance(exc, RuntimeReadinessError):
                    state["message"] = str(exc)
                    return finish("engineering_review_required")
                state["error"] = f"{type(exc).__name__}: {exc}"
                finish("failed")
                raise
    finally:
        stop.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "status", "report", "stop"), default="run")
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--prior-root", type=Path, default=PRIOR)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--support-seconds", type=float, default=0.)
    parser.add_argument("--stage", choices=("software", "initialization", "readiness", "development", "all"), default="all")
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
        print(canonical_json(run(args.root, source_root=args.source_root, prior_root=args.prior_root,
            model_path=args.model_path, offline=args.offline, resume=args.resume,
            stage=args.stage, support_seconds=args.support_seconds)), flush=True)
