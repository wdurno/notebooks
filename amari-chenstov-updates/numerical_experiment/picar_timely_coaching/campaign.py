"""Eight-hour Fix 8 campaign with protected learning and durable recovery."""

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
from numerical_experiment.picar_head_rank.reuse import load_state, receipt, verify_file
from . import VERSION
from .config import (PROJECT, OUTPUT, INCUMBENT, NOTEBOOK, TOTAL, COLLECTION, MAX_HOURS,
                     PREPARATION_HOURS, LEARNING_HOURS, CLOSEOUT_HOURS, seed, fingerprints)


def read_completed(root, *, model_path=None, max_hours=MAX_HOURS):
    parent = Path(root) / "orchestration"
    if not (parent / "COMPLETED").exists():
        return None
    config = json.loads((parent / "config.json").read_text())
    if model_path is not None and str(Path(model_path).resolve()) != config.get("model_path"):
        raise ValueError("completed result uses a different model override")
    if max_hours != config["protocol"]["max_hours"]:
        raise ValueError("completed result uses a different active ceiling")
    seal = receipt(parent)
    verify_file(parent / "transactions" / seal["commit_id"] / "state.pt", seal["state"])
    summary = json.loads((parent / "summary.json").read_text())
    if summary.get("version") != VERSION:
        raise ValueError("unsupported completed Fix 8 result")
    return summary


def run(output=OUTPUT, *, model_path=None, offline=False, resume=False,
        stage="all", support_seconds=0., max_hours=MAX_HOURS, prior_attempt=None):
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "cache/matplotlib"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(2)
    if not math.isfinite(max_hours) or not 0 < max_hours <= MAX_HOURS:
        raise ValueError("Fix 8 has an eight-hour active ceiling")
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("support seconds must be finite and nonnegative")
    root = Path(output).resolve()
    if resume:
        completed = read_completed(root, model_path=model_path, max_hours=max_hours)
        if completed is not None:
            return completed
    root.mkdir(parents=True, exist_ok=True)
    from numerical_experiment.picar_initialization_repair.config import SOURCE, RANK_SOURCE
    from numerical_experiment.picar_initialization_repair.sources import resolve
    from numerical_experiment.picar_initialization_repair.report import load_report
    from numerical_experiment.picar_coaching.config import seed as inherited_seed
    assets = resolve(SOURCE, RANK_SOURCE)
    original_units = [u for u in load_report(INCUMBENT)["units"]
                      if u["summary"]["operation"] == "original_dataset"]
    if len(original_units) != 1:
        raise ValueError("verified original dataset is ambiguous")
    original_path = Path(original_units[0]["path"])
    old_config = root / "orchestration/config.json"
    if resume and old_config.exists() and model_path is None:
        model_path = json.loads(old_config.read_text()).get("model_path")
    if resume and old_config.exists() and prior_attempt is None:
        prior_attempt = json.loads(old_config.read_text()).get("prior_attempt", {}).get("root")
    prior = {}
    if prior_attempt is not None:
        previous_root = Path(prior_attempt).resolve()
        previous = json.loads((previous_root / "progress.json").read_text())
        if previous_root == root or previous["status"] == "running":
            raise ValueError("prior attempt must be a distinct stopped campaign")
        prior = {"root": str(previous_root), "charged_seconds": previous["charged_seconds"],
            "support_seconds": previous.get("support_seconds", 0.),
            "progress_sha256": sha256_file(previous_root / "progress.json"),
            "reason": "Preserve failed diagnostic version and carry its entire active ledger once"}
    identity = {"schema_version": 1, "version": VERSION, "sources": fingerprints(),
        "source_receipts": assets["receipts"], "original_dataset": receipt(original_path), "prior_attempt": prior,
        "original_dataset_path": str(original_path), "recipe": asdict(assets["recipe"]),
        "theory_sha256": sha256_file(PROJECT / "mathematical_overview.ipynb"),
        "model_path": str(Path(model_path).resolve()) if model_path else None,
        "protocol": {"conditions": ["G"], "collection": COLLECTION, "total": TOTAL,
            "guidance_clock": "per_action", "guidance_initial": .5,
            "guidance_fade_start": 128, "guidance_zero": 768, "difficulty_final": 896,
            "critic_head_parameter_seed": 199001,
            "initial_fisher_seed": inherited_seed("initial_fisher"),
            "reward_mode": "task_only", "adherence_enabled": False,
            "max_hours": max_hours, "learning_hours": LEARNING_HOURS,
            "seeds": {n: seed(n) for n in ("collection", "episode_split", "distillation", "critic_initialization",
                                           "trajectory:0", "trajectory:1", "development")}}}
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root / "orchestration", identity, resume=resume,
                      checkpoint_policy="journal-v1", reserve_bytes=20_000_000_000) as parent:
            if parent.completed:
                return json.loads((parent.root / "summary.json").read_text())
            history = root / "history.ipynb"
            if not history.exists():
                _atomic_bytes(history, NOTEBOOK.read_bytes())
            state = parent.load_checkpoint(trusted=True) or {"charged_seconds": prior.get("charged_seconds", 0.),
                "support_total": prior.get("support_seconds", 0.), "unit_charges": {}, "completed": [], "decisions": [],
                "status": "running", "learning_seconds": 0., "completed_trajectories": 0}
            # CLI support_seconds is a cumulative total, so repeating a resume
            # invocation cannot charge an identical implementation interval twice.
            added_support = max(0., support_seconds - state["support_total"])
            state["charged_seconds"] += added_support
            state["support_total"] = max(support_seconds, state["support_total"])
            began, base = time.monotonic(), state["charged_seconds"]
            state["status"] = "running"
            active, active_started, active_prior = None, None, 0.
            label, last_save, last_report, last_storage = "software", 0., 0., 0.
            storage = {}

            def elapsed():
                return base + time.monotonic() - began

            def refresh():
                from .report import build_notebook
                build_notebook(root, NOTEBOOK, base_notebook=history)

            def progress(force=False, final=False):
                nonlocal last_save, last_report, last_storage, storage
                now = time.monotonic()
                if now - last_storage > 300:
                    storage = check_storage(PROJECT / "cache/numerical_experiment/picar",
                        quota_bytes=500_000_000_000, reserve_bytes=20_000_000_000)
                    last_storage = now
                if force or now - last_save >= 30 or stop.check():
                    if active is not None and active_started is not None:
                        state["unit_charges"][str(active)] = active_prior + now - active_started
                    child = json.loads((active / "progress.json").read_text()) if active and (active / "progress.json").exists() else {}
                    state["charged_seconds"] = elapsed()
                    row = {"schema_version": 1, "version": VERSION, "status": state["status"],
                        "stage": label, "charged_seconds": elapsed(), "support_seconds": state["support_total"],
                        "completed_units": len(state["completed"]), "planned_units": 16,
                        "completed_trajectories": state["completed_trajectories"],
                        "active_unit": str(active) if active else None, "active_progress": child,
                        "forecast": state.get("forecast", {"remaining_hours": [5., 7.]}),
                        "max_hours": max_hours, "preparation_budget_h": PREPARATION_HOURS,
                        "protected_learning_h": LEARNING_HOURS, "storage": storage,
                        "decisions": state["decisions"]}
                    # At most thirty unsaved active seconds remain charged after
                    # abrupt loss; user borrowing time never advances the ledger.
                    parent.checkpoint({**state, "charged_seconds": elapsed() + (0 if final else 30)}, progress=row)
                    _atomic_bytes(root / "progress.json", (canonical_json(row) + "\n").encode())
                    last_save = now
                if force or now - last_report >= 600:
                    refresh()
                    last_report = now
                if not final:
                    if stop.check():
                        raise InterruptedError("Fix 8 checkpointed; use --resume --clear-stop")
                    if elapsed() >= (max_hours - CLOSEOUT_HOURS) * 3600:
                        raise TimeoutError("Fix 8 closeout reserve reached")
                    if "learning_admitted_at" not in state and elapsed() >= PREPARATION_HOURS * 3600:
                        raise TimeoutError("Fix 8 preparation cap reached; protected learning allocation remains")

            def check():
                progress()

            def unit(operation, settings, callback):
                nonlocal active, active_started, active_prior, label
                label = operation + " " + str(settings.get("index", ""))
                config = {**identity, "operation": operation, "settings": settings}
                suffix = hashlib.sha256(canonical_json(config).encode()).hexdigest()[:12]
                active = root / "units" / f"{operation}-{suffix}"
                with RunStore(active, config, resume=resume, checkpoint_policy="journal-v1",
                              reserve_bytes=20_000_000_000) as store:
                    if store.completed:
                        result = json.loads((active / "summary.json").read_text())
                    else:
                        active_started, active_prior = time.monotonic(), state["unit_charges"].get(str(active), 0.)
                        progress(force=True)
                        result = callback(store)
                        if fingerprints() != identity["sources"]:
                            raise ValueError("Fix 8 scientific sources changed; use a separately versioned root")
                        result = scalar_state({**result, "schema_version": 1, "version": VERSION,
                            "operation": operation, "settings": settings, "unit_path": str(active),
                            "active_seconds": active_prior + time.monotonic() - active_started})
                        if store._current is None:
                            store.checkpoint({"stage": "done"})
                        store.complete(result)
                if str(active) not in state["completed"]:
                    state["completed"].append(str(active))
                print(canonical_json({"operation": operation, "settings": settings,
                                      "status": "completed", "unit": str(active)}), flush=True)
                active, active_started = None, None
                progress(force=True)
                return result

            def software(store):
                tests = sorted((PROJECT / "test/unit").glob("test_picar_timely_*.py"))
                tests += [PROJECT / "test/unit" / name for name in (
                    "test_picar_incumbent_execution.py", "test_picar_coaching_video.py",
                    "test_picar_coaching_task_only.py", "test_picar_incumbent_numerics.py",
                    "test_picar_coaching_runtime.py")]
                test = subprocess.run([sys.executable, "-m", "pytest", "-q", *map(str, tests)],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600,
                    env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                store._write_root("pytest.txt", test.stdout.encode())
                if test.returncode:
                    raise RuntimeError(test.stdout[-8000:])
                with tarfile.open(store.root / "sources.tar.gz", "w:gz") as archive:
                    for name in identity["sources"]:
                        archive.add(PROJECT / name, arcname=name)
                    for name in ("numerical_experiment/picar_coaching/video.py",
                                 "numerical_experiment/picar_timely_coaching/report.py"):
                        archive.add(PROJECT / name, arcname=name)
                return {"passed": True, "tests": test.stdout.strip().splitlines()[-1]}

            def learner(heads_state=None, component="development"):
                from numerical_experiment.picar_head_awac.model import Heads
                from numerical_experiment.picar_head_awac.learner import Learner
                from numerical_experiment.picar_head_awac.archive import Archive
                heads = Heads()
                heads.load_state_dict(assets["heads"] if heads_state is None else heads_state)
                result = Learner(heads, assets["recipe"], seed(component), "td_fd")
                result.archive = Archive.from_state_dict(assets["archive"], device="cpu")
                return result

            try:
                progress(force=True)
                unit("software", {}, software)
                if stage == "software":
                    state["status"] = "software_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA required for frozen Qwen roles")
                from numerical_experiment.picar.models import load_qwen_model
                from numerical_experiment.picar_phase2_rescue.model import NormalizedStudent
                from numerical_experiment.picar_reward_repair.config import MODEL_SEED, NORMALIZATION, DEFAULT_REFERENCES
                from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
                from numerical_experiment.picar_head_awac.data import apply_parameters
                from numerical_experiment.picar_head_awac.model import FrozenFeatures
                from numerical_experiment.picar_coaching.initialization import restore_representation, representation_parameters, initial_fisher
                from numerical_experiment.picar_initialization_repair.data import parity, distillation_features, head_features
                from numerical_experiment.picar_initialization_repair.numerics import distill, merge_stm, capture_merge_outputs, verify_merge_equivalence, load_distillation
                from numerical_experiment.picar_initialization_repair.sources import validate_union
                from numerical_experiment.picar_initialization_repair.execution import collection_summary
                from numerical_experiment.picar_initialization_repair.campaign import panels_from_source, behavior
                from numerical_experiment.picar_head_awac.initialization import fit as fit_critics
                from .trajectory import TimelyTrajectory, evaluate
                from .development import geometry_audit

                label = "loading pinned frozen Qwen"
                progress(force=True)
                raw = load_qwen_model(**({"model_path": model_path} if model_path else {}),
                    local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
                    hidden_size=64, context_length=4, return_bins=161, min_pixels=56*56,
                    max_pixels=19200, max_tokens=2048).eval()
                raw.encoder.enable_prefix_cache = True
                model = NormalizedStudent(raw, mode=NORMALIZATION, eps=1e-6).eval()
                apply_parameters(model, {"parameters": assets["parameters"]})
                model.requires_grad_(False)
                for module in (model.projection, model.recurrent, model.action_head, model.return_head):
                    module.cpu()
                incumbent_parameters = representation_parameters(model)
                original = load_state(original_path)["records"]
                original_frames = FrameStore(original_path / "frames", readonly=True)
                unit("restoration", {}, lambda store: {**parity(model, assets, original, original_frames, store, check),
                    "original_dataset_receipt": identity["original_dataset"], "original_histories": len(original)})
                references = load_references(DEFAULT_REFERENCES, root / "reference_bundle")
                scorer = WidthScorer(model.encoder, references, root / "score_cache")
                unit("coach_geometry", {}, lambda store: geometry_audit(store, check))
                for index in range(2):
                    def teacher_trial(store, index=index):
                        runner = TimelyTrajectory(learner(), None, scorer, store, check, model=model,
                            condition="G", phase="initialization", collection=True,
                            seed=seed(f"teacher-diagnostic:{index}"), total=1)
                        return {**collection_summary(runner.run(), runner.s), "diagnostic_only": True}
                    unit("teacher_diagnostic", {"condition": "G", "index": index}, teacher_trial)
                if stage == "coach":
                    state["status"] = "coach_development_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}

                def collect(store):
                    runner = TimelyTrajectory(learner(), None, scorer, store, check, model=model,
                        condition="G", phase="initialization", collection=True,
                        seed=seed("collection"), total=COLLECTION)
                    return collection_summary(runner.run(), runner.s)
                collected_unit = unit("collection", {"condition": "G"}, collect)
                collected = load_state(collected_unit["unit_path"])
                added = []
                for record in collected["initial_records"]:
                    item = copy.deepcopy(record)
                    ep = "fix8/new/" + item["episode_id"]
                    hashed = hashlib.sha256(f"{seed('episode_split')}:{ep}".encode()).digest()
                    item.update(id="fix8/G/" + item["id"], episode_id=ep, origin="new",
                                validation=int.from_bytes(hashed[:8], "big") % 5 == 0)
                    added.append(item)
                union = validate_union(original + added)
                frames = FrameStore(Path(collected_unit["unit_path"]) / "frames", readonly=True)
                datasets = [(original, original_frames), (added, frames)]
                semantic_unit = unit("distillation_features", {"condition": "G"},
                    lambda store: distillation_features(model, datasets, store, check))
                semantic = load_state(semantic_unit["unit_path"])["records"]
                before = capture_merge_outputs(model, semantic[:3])
                merge = merge_stm(model)
                merge["forward_verification"] = verify_merge_equivalence(model, semantic[:3], before)
                pristine = representation_parameters(model)
                fitted_unit = unit("distillation", {"condition": "G"}, lambda store: {
                    **distill(model, semantic, pristine, store, check, learning_rate=.0001,
                        max_epochs=120, batch_size=64, min_epochs=40, patience=20, seed=seed("distillation")),
                    "stm_merge": merge})
                fitted = load_distillation(fitted_unit["unit_path"])
                restore_representation(model, fitted["selected_parameters"])
                candidate_heads = copy.deepcopy(assets["heads"])
                candidate_heads["actor.ltm.weight"] = model.action_head.ltm.weight.detach().cpu().clone()
                candidate_heads["actor.ltm.bias"] = model.action_head.ltm.bias.detach().cpu().clone()
                candidate_heads["actor.stm.B"].zero_()
                development = unit("development", {"condition": "G"}, lambda store: evaluate(
                    model, learner(candidate_heads), scorer, store, check, panels=panels_from_source(SOURCE)))
                observed = behavior(development)
                collapsed = observed["initial_A"]["successes"] == 0
                if collapsed:
                    restore_representation(model, pristine)
                    candidate_heads = copy.deepcopy(assets["heads"])
                accepted_parameters = representation_parameters(model)

                def selection(store):
                    store.checkpoint({"parameters": accepted_parameters, "heads": candidate_heads})
                    return {"condition": "G", "epoch_zero_fallback": collapsed,
                        "selected_epoch": 0 if collapsed else fitted_unit["selected_epoch"],
                        "development": observed, "fresh_decisions_frozen": True,
                        "reason": "Preserve incumbent after clear development collapse" if collapsed else
                                  "Best validation fit retains useful development capability; proceed with recorded tradeoffs"}
                selected = unit("selection", {}, selection)
                accepted = load_state(selected["unit_path"])
                restore_representation(model, accepted["parameters"])
                prepared_unit = unit("features", {"condition": "G"}, lambda store:
                    head_features(model, datasets, store, check, selected["unit_path"]))
                prepared = load_state(prepared_unit["unit_path"])
                actor_before = {k: v.clone() for k, v in accepted["heads"].items() if k.startswith("actor.")}

                def critics(store):
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(seed("critic_initialization"))
                        result = fit_critics(prepared, store, check, "cpu")
                    if any(not torch.equal(result["selected_heads"][k], v) for k, v in actor_before.items()):
                        raise ValueError("critic initialization changed the accepted actor")
                    return {"curves": result["curves"], "actor_preserved": True,
                            "head_parameter_seed": 199001}
                critics_unit = unit("initial_fit", {"condition": "G"}, critics)
                critics_state = load_state(critics_unit["unit_path"])
                fisher = unit("initial_archive", {"condition": "G"}, lambda store:
                    initial_fisher(critics_state, prepared["train"], assets["recipe"], store, check))
                initialized = load_state(fisher["unit_path"])["learner"]
                state["decisions"] = [selected]
                state["forecast"] = {"remaining_hours": [4.45, 4.75],
                    "basis": "Two full G paths; historical scored trajectories cost 2.22--2.31 hours each"}
                if stage == "initialization":
                    state["status"] = "initialization_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                if "learning_admitted_at" not in state:
                    state["learning_admitted_at"] = elapsed()
                progress(force=True)
                paths = []
                initial_panels = None
                for index in range(2):
                    def trajectory(store, index=index):
                        restore_representation(model, accepted["parameters"])
                        from numerical_experiment.picar_head_awac.archive import Archive
                        live = learner(critics_state["selected_heads"], component=f"trajectory:{index}")
                        live.archive = Archive.from_state_dict(initialized["archive"], device="cpu")
                        # Fresh construction resets online moments/counters and
                        # component RNGs at the same fitted head/Fisher anchor.
                        features = FrozenFeatures(model, selected["unit_path"])
                        runner = TimelyTrajectory(live, features, scorer, store, check, model=model,
                            condition="G", phase="assessment", seed=seed(f"trajectory:{index}"), total=TOTAL,
                            initial_training_ids=[r["id"] for r in prepared["train"]])
                        if initial_panels is not None and not runner.s["evaluations"]:
                            runner.s["evaluations"] = copy.deepcopy(initial_panels)
                            runner.s["stage"] = "collect"
                        return runner.run()
                    result = unit("trajectory", {"condition": "G", "index": index, "total": TOTAL,
                        "seed": seed(f"trajectory:{index}")}, trajectory)
                    paths.append(result)
                    initial_panels = copy.deepcopy([p for p in result["evaluations"] if p["n"] == 0])
                    for panel in initial_panels:
                        for episode in panel["episodes"]:
                            episode["reused_from_unit"] = result["unit_path"]
                            for video in episode.get("videos", []):
                                if isinstance(video, dict) and not Path(video["path"]).is_absolute():
                                    video["path"] = str(Path(result["unit_path"]) / video["path"])
                    state["completed_trajectories"] = index + 1
                    state["forecast"] = {"remaining_hours": [2.2, 2.4] if index == 0 else [0., .5]}
                    progress(force=True)

                def audit(store):
                    receipts = [receipt(Path(path)) for path in state["completed"]]
                    for result in paths:
                        runtime = load_state(result["unit_path"])
                        retired = runtime["retired_ids"]
                        if len(retired) != len(set(retired)) or len(result["evaluations"]) != 10:
                            raise ValueError("retirement or assessment count failed integrity")
                        if set(retired).intersection(r["id"] for r in prepared["train"]):
                            raise ValueError("initialization evidence reinserted as retired online data")
                    return {"passed": True, "receipts": receipts, "initial_counts": union,
                        "theory_unchanged": sha256_file(PROJECT / "mathematical_overview.ipynb") == identity["theory_sha256"],
                        "completed_trajectories": 2, "independent_initializations": 1}
                audited = unit("final_audit", {}, audit)
                state["status"] = "completed"
                progress(force=True, final=True)
                result = {"version": VERSION, "status": "completed", "charged_seconds": elapsed(),
                    "completed": state["completed"], "trajectories": [p["unit_path"] for p in paths],
                    "selection": selected["unit_path"], "audit": audited["unit_path"]}
                parent.complete(result)
                refresh()
                return result
            except BaseException as exc:
                state["status"] = "paused" if isinstance(exc, InterruptedError) else "budget_paused" if isinstance(exc, TimeoutError) else "error"
                state["last_error"] = type(exc).__name__ + ": " + str(exc)
                progress(force=True, final=True)
                raise
    finally:
        stop.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="run", choices=("run", "status", "report", "stop"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--stage", choices=("software", "coach", "initialization", "all"), default="all")
    parser.add_argument("--support-seconds", type=float, default=0.)
    parser.add_argument("--prior-attempt", type=Path)
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    args = parser.parse_args()
    if args.command == "stop":
        args.output.mkdir(parents=True, exist_ok=True)
        _atomic_bytes(args.output / "STOP", b"stop requested\n")
        print("Stop requested; current transaction will checkpoint.")
        return
    if args.command == "status":
        print((args.output / "progress.json").read_text())
        return
    if args.command == "report":
        from .report import build_notebook
        build_notebook(args.output, NOTEBOOK, base_notebook=args.output / "history.ipynb")
        print(NOTEBOOK)
        return
    if args.clear_stop:
        (args.output / "STOP").unlink(missing_ok=True)
    print(canonical_json(run(args.output, model_path=args.model_path, offline=args.offline,
        resume=args.resume, stage=args.stage, support_seconds=args.support_seconds, max_hours=args.max_hours,
        prior_attempt=args.prior_attempt)))


if __name__ == "__main__":
    main()
