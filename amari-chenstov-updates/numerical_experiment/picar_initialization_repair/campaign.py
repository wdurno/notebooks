"""Resumable, ten-hour incumbent initialization repair; simulator only."""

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
import time

import torch

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.runtime import StopController, check_storage, sha256_file
from numerical_experiment.picar.storage import RunStore, FrameStore, _atomic_bytes
from numerical_experiment.picar_head_rank.reuse import load_state, receipt, verify_file
from numerical_experiment.picar_head_awac.campaign import scalar_state
from . import VERSION
from .config import PROJECT, OUTPUT, SOURCE, RANK_SOURCE, NOTEBOOK, MAX_HOURS, fingerprints, seed


def panels_from_source(source):
    paths = [p for p in (Path(source) / "units").glob("initial_evaluation-*/summary.json")
             if json.loads(p.read_text())["settings"].get("phase") == "confirmation"]
    if len(paths) != 1:
        raise ValueError("original four-layout initialization panel is ambiguous")
    return [{"environment": p["environment"], "seeds": [e["seed"] for e in p["episodes"]]}
            for p in load_state(paths[0].parent)["evaluations"]]


def behavior(result):
    return {p["environment"]: {"successes": sum(e["success"] for e in p["episodes"]),
        "episodes": len(p["episodes"]),
        "mean_return": math.fsum(e["raw_return"] for e in p["episodes"]) / len(p["episodes"])}
        for p in result["evaluations"]}


def resolve_handoff_review(value):
    if value is None:
        return {}
    review = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else copy.deepcopy(value)
    approved = review.get("approved_conditions")
    if (review.get("schema_version") != 1 or review.get("scope") != "development_only_before_fresh"
            or not isinstance(approved, list) or any(type(c) is not str for c in approved)
            or len(approved) != len(set(approved))
            or not set(approved) <= {"U", "G"} or not isinstance(review.get("reason"), str)
            or not review["reason"] or not isinstance(review.get("candidate_units"), dict)
            or set(review["candidate_units"]) != {"U", "G"}
            or not isinstance(review.get("development_receipts"), dict)
            or set(review["development_receipts"]) != {"U", "G"}
            or not isinstance(review.get("language_probe"), dict)):
        raise ValueError("invalid development-only handoff review")
    for source in [review["language_probe"], *review["development_receipts"].values()]:
        if receipt(source["unit"]) != source:
            raise ValueError("handoff-review source receipt changed")
    return review


def publish_reuse_index(root, reused):
    path = root / "reused_units.json"
    data = (canonical_json(reused) + "\n").encode()
    if path.is_symlink() or path.exists() and not path.is_file():
        raise ValueError("invalid development reuse index")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("development reuse index differs; use a new output identity")
        return
    _atomic_bytes(path, data)


def completed_result(root, *, source, rank_source, model_path, prior_attempt,
                     reuse_development, handoff_review, max_hours):
    """Reading a sealed result never executes its historical producer or rewrites metadata."""
    parent = root / "orchestration"
    if not (parent / "COMPLETED").exists():
        return None
    stored = json.loads((parent / "config.json").read_text())
    if stored.get("version") != VERSION:
        raise ValueError("unsupported completed Fix7 version")
    for requested, default, expected in ((source, SOURCE, stored["source"]),
                                          (rank_source, RANK_SOURCE, stored["rank_source"])):
        if Path(requested).resolve() not in {Path(default).resolve(), Path(expected).resolve()}:
            raise ValueError("completed result has different source settings")
    for requested, expected in ((model_path, stored.get("model_path")),
                                (prior_attempt, stored.get("prior_attempt", {}).get("root")),
                                (reuse_development, stored.get("reuse_development", {}).get("root"))):
        if requested is not None and (expected is None or Path(requested).resolve() != Path(expected).resolve()):
            raise ValueError("completed result has different source settings")
    if max_hours not in (MAX_HOURS, stored["protocol"]["active_ceiling_hours"]):
        raise ValueError("completed result has different active ceiling")
    if handoff_review is not None and resolve_handoff_review(handoff_review) != stored.get("handoff_review", {}):
        raise ValueError("completed result has different handoff review")
    seal = receipt(parent)
    verify_file(parent / "transactions" / seal["commit_id"] / "state.pt", seal["state"])
    return json.loads((parent / "summary.json").read_text())


def run(output=OUTPUT, source=SOURCE, rank_source=RANK_SOURCE, *, model_path=None,
        offline=False, resume=False, stage="all", max_hours=MAX_HOURS, prior_attempt=None,
        reuse_development=None, handoff_review=None):
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "cache/matplotlib"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(2)
    if not math.isfinite(max_hours) or not 0 < max_hours <= MAX_HOURS:
        raise ValueError("Fix 7 has a ten-hour active ceiling")
    root, source, rank_source = Path(output).resolve(), Path(source).resolve(), Path(rank_source).resolve()
    if resume:
        complete = completed_result(root, source=source, rank_source=rank_source, model_path=model_path,
            prior_attempt=prior_attempt, reuse_development=reuse_development,
            handoff_review=handoff_review, max_hours=max_hours)
        if complete is not None:
            return complete
    root.mkdir(parents=True, exist_ok=True)
    old_config = root / "orchestration/config.json"
    if resume and old_config.exists() and model_path is None:
        model_path = json.loads(old_config.read_text()).get("model_path")
    if resume and old_config.exists() and prior_attempt is None:
        prior_attempt = json.loads(old_config.read_text()).get("prior_attempt", {}).get("root")
    if resume and old_config.exists() and reuse_development is None:
        reuse_development = json.loads(old_config.read_text()).get("reuse_development", {}).get("root")
    if resume and old_config.exists() and handoff_review is None:
        handoff_review = json.loads(old_config.read_text()).get("handoff_review") or None
    if reuse_development is not None and model_path is None:
        model_path = json.loads((Path(reuse_development) / "orchestration/config.json").read_text()).get("model_path")
    prior = {}
    if prior_attempt is not None:
        prior_root = Path(prior_attempt).resolve()
        if prior_root == root:
            raise ValueError("a prior attempt cannot be the current root")
        previous = json.loads((prior_root / "progress.json").read_text())
        if previous["status"] in {"running", "paused"}:
            raise ValueError("prior attempt must have closed its current diagnostic stage")
        prior = {"root": str(prior_root), "charged_seconds": previous["charged_seconds"],
            "progress_sha256": sha256_file(prior_root / "progress.json"),
            "config_sha256": sha256_file(prior_root / "orchestration/config.json"),
            "report": str(prior_root.parent / (prior_root.name + "-development.ipynb")),
            "reason": "Preserve completed development and carry its active time into a separately versioned repair."}
    from .sources import resolve, original_records
    assets = resolve(source, rank_source)
    reviewed = resolve_handoff_review(handoff_review)
    identity = {"version": VERSION, "schema_version": 1, "source": str(source),
        "rank_source": str(rank_source), "source_receipts": assets["receipts"],
        "sources": fingerprints(), "model_path": str(Path(model_path).resolve()) if model_path else None,
        "prior_attempt": prior,
        "theory_sha256": sha256_file(PROJECT / "mathematical_overview.ipynb"),
        "handoff_review": reviewed,
        "recipe": asdict(assets["recipe"]), "protocol": {"revision": "v6-development-reviewed-closeout", "collection": 512,
            "guidance_probability": .5, "conditions": ["I", "U", "G"],
            "initialization_only": True, "reward_mode": "task_only_signed_square",
            "seeds": {name: seed(name) for name in ("collection", "new_episode_split", "distillation", "fresh")},
            "fresh_episodes_per_environment": 8, "active_ceiling_hours": 10., "physical_motion": False}}
    from .reuse import resolve_reuse, lookup
    reused = resolve_reuse(reuse_development, identity) if reuse_development else {}
    identity["reuse_development"] = reused
    if reused:
        publish_reuse_index(root, reused)
    stop = StopController(root)
    stop.install()
    try:
        with RunStore(root / "orchestration", identity, resume=resume, checkpoint_policy="journal-v1",
                      reserve_bytes=20_000_000_000) as parent:
            if parent.completed:
                return json.loads((parent.root / "summary.json").read_text())
            history = root / "history.ipynb"
            if not history.exists():
                base_history = Path(reused["root"]) / "history.ipynb" if reused else NOTEBOOK
                _atomic_bytes(history, base_history.read_bytes())
            state = parent.load_checkpoint(trusted=True) or {"charged_seconds": prior.get("charged_seconds", 0.), "completed": [],
                "unit_charges": {}, "decisions": [], "status": "running",
                "forecast": {"remaining_hours": [2., 4.]}, "planned_units": 36}
            state["status"] = "running"
            began, base = time.monotonic(), state["charged_seconds"]
            active, active_started, active_prior = None, None, 0.
            label, last_save, last_report, last_storage = "source restoration", 0., 0., 0.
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
                    state["charged_seconds"] = elapsed()
                    child = json.loads((active / "progress.json").read_text()) if active and (active / "progress.json").exists() else {}
                    row = {"version": VERSION, "schema_version": 1, "status": state["status"],
                        "stage": label, "charged_seconds": elapsed(), "completed_units": len(state["completed"]),
                        "planned_units": state["planned_units"], "active_unit": str(active) if active else None,
                        "active_progress": child, "forecast": state["forecast"], "storage": storage,
                        "decisions": state["decisions"], "max_hours": max_hours, "prior_attempt": prior,
                        "handoff_review": reviewed}
                    parent.checkpoint({**state, "charged_seconds": elapsed() + (0 if final else 30)}, progress=row)
                    _atomic_bytes(root / "progress.json", (canonical_json(row) + "\n").encode())
                    last_save = now
                if force or now - last_report >= 600:
                    refresh()
                    last_report = now
                if not final:
                    if stop.check():
                        raise InterruptedError("Fix 7 checkpointed; resume with --resume --clear-stop")
                    if elapsed() >= max_hours * 3600 - 1800:
                        raise TimeoutError("Fix 7 development allocation consumed; closeout reserve retained")

            def check():
                progress()

            def unit(operation, settings, callback):
                nonlocal active, active_started, active_prior, label
                label = operation + " " + settings.get("condition", "")
                result = lookup(reused, operation, settings)
                if result is not None:
                    if result["unit_path"] not in state["completed"]:
                        state["completed"].append(result["unit_path"])
                    progress(force=True)
                    return result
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
                            raise ValueError("Fix 7 scientific source changed while executing")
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

            def learner(heads_state=None):
                from numerical_experiment.picar_head_awac.model import Heads
                from numerical_experiment.picar_head_awac.learner import Learner
                from numerical_experiment.picar_head_awac.archive import Archive
                heads = Heads()
                heads.load_state_dict(assets["heads"] if heads_state is None else heads_state)
                result = Learner(heads, assets["recipe"], seed("evaluation"), "td_fd")
                result.archive = Archive.from_state_dict(assets["archive"], device="cpu")
                return result

            def software(store):
                tests = sorted((PROJECT / "test/unit").glob("test_picar_incumbent_*.py"))
                result = subprocess.run([sys.executable, "-m", "pytest", "-q", *map(str, tests)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
                    env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                store._write_root("pytest.txt", result.stdout.encode())
                if result.returncode:
                    raise RuntimeError(result.stdout[-7000:])
                import tarfile
                with tarfile.open(store.root / "sources.tar.gz", "w:gz") as archive:
                    for name in identity["sources"]:
                        archive.add(PROJECT / name, arcname=name)
                return {"passed": True, "tests": result.stdout.strip().splitlines()[-1]}

            try:
                progress(force=True)
                unit("software", {}, software)
                if stage == "software":
                    state["status"] = "software_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                from numerical_experiment.picar.models import load_qwen_model
                from numerical_experiment.picar_phase2_rescue.model import NormalizedStudent
                from numerical_experiment.picar_reward_repair.config import MODEL_SEED, NORMALIZATION, DEFAULT_REFERENCES
                from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
                from numerical_experiment.picar_head_awac.data import apply_parameters
                from numerical_experiment.picar_coaching.initialization import restore_representation, representation_parameters
                from .data import parity, distillation_features, new_records, head_features
                from .execution import evaluate, audit_teacher, collector, collection_summary, PROMPTS
                from .numerics import distill, merge_stm, capture_merge_outputs, verify_merge_equivalence, load_distillation
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is required for the frozen Qwen roles")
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
                original_unit = unit("original_dataset", {}, lambda store: {
                    "histories": len(original_records(source, assets, store, check)["records"]),
                    "train_count": 515, "validation_count": 65, "new_observations": 0})
                original = load_state(original_unit["unit_path"])["records"]
                original_frames = FrameStore(Path(original_unit["unit_path"]) / "frames", readonly=True)
                unit("restoration", {}, lambda store: parity(model, assets, original, original_frames, store, check))
                references = load_references(DEFAULT_REFERENCES, root / "reference_bundle")
                scorer = WidthScorer(model.encoder, references, root / "score_cache")
                dev_panels = panels_from_source(source)
                incumbent_old = unit("parity_rollouts", {"condition": "I", "interface": "old", "phase": "development"},
                    lambda store: evaluate(model, learner(), scorer, store, check, panels=dev_panels))
                incumbent = unit("parity_rollouts", {"condition": "I", "interface": "new", "phase": "development"},
                    lambda store: evaluate(model, learner(), scorer, store, check, panels=dev_panels, interface="new"))
                state["forecast"] = {"remaining_hours": [3.25, 6.25], "basis": "restoration complete; collection and assessed fits remain"}
                state["decisions"].append({"stage": "7A", "old_behavior": behavior(incumbent_old),
                    "new_behavior": behavior(incumbent), "reason": "Numerical parity plus matched real-time rollouts, with timing variation recorded."}) if not any(d.get("stage") == "7A" for d in state["decisions"]) else None
                if stage == "restore":
                    state["status"] = "restoration_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                chosen = None
                for number, prompt in enumerate(PROMPTS):
                    audited = unit("teacher_audit", {"prompt": number}, lambda store, prompt=prompt: audit_teacher(model, prompt, store, check))
                    if audited["ready"]:
                        chosen = number
                        break
                if chosen is None:
                    state["status"] = "teacher_repair_needed"
                    progress(force=True, final=True)
                    return {"status": state["status"], "reason": "Inspect prompt diagnostics before collecting a replacement dataset."}
                prompt = PROMPTS[chosen]
                for condition in ("U", "G"):
                    unit("teacher_rollout", {"condition": condition, "prompt": chosen, "phase": "development"},
                        lambda store, condition=condition: collection_summary(
                            (runner := collector(model, learner(), scorer, store, check, condition=condition,
                                prompt=prompt, total=1, stream_seed=seed("teacher_rollout"))).run(), runner.s))
                if stage == "teacher":
                    state["status"] = "teacher_diagnostics_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                datasets = {}
                for condition in ("U", "G"):
                    restore_representation(model, incumbent_parameters)
                    settings = {"condition": condition, "prompt": chosen}
                    collected_unit = unit("collection", settings, lambda store, condition=condition: collection_summary(
                        (runner := collector(model, learner(), scorer, store, check, condition=condition, prompt=prompt)).run(), runner.s))
                    collected = load_state(collected_unit["unit_path"])
                    added = new_records(collected, condition)
                    frames = FrameStore(Path(collected_unit["unit_path"]) / "frames", readonly=True)
                    sources = [(original, original_frames), (added, frames)]
                    semantic_unit = unit("distillation_features", settings,
                        lambda store: distillation_features(model, sources, store, check))
                    semantic = load_state(semantic_unit["unit_path"])["records"]
                    merge_before = capture_merge_outputs(model, semantic[:3])
                    merge_receipt = merge_stm(model)
                    merge_receipt["forward_verification"] = verify_merge_equivalence(model, semantic[:3], merge_before)
                    pristine = representation_parameters(model)
                    datasets[condition] = {"semantic": semantic, "pristine": pristine,
                        "merge_receipt": merge_receipt, "sources": sources}

                def fit_pair(rate, epochs, protocol, *, batch_size=16, min_epochs=6, patience=4):
                    pair = {}
                    for condition, dataset in datasets.items():
                        settings = {"condition": condition, "prompt": chosen, "protocol": protocol,
                                    "learning_rate": rate, "max_epochs": epochs}
                        if (batch_size, min_epochs, patience) != (16, 6, 4):
                            settings.update(batch_size=batch_size, min_epochs=min_epochs, patience=patience)
                        fitted_unit = unit("distillation", settings,
                            lambda store, dataset=dataset: {**distill(model, dataset["semantic"], dataset["pristine"], store, check,
                                max_epochs=epochs, learning_rate=rate, batch_size=batch_size, seed=seed("distillation"),
                                min_epochs=min_epochs, patience=patience),
                                "stm_merge": dataset["merge_receipt"]})
                        fitted = load_distillation(fitted_unit["unit_path"])
                        restore_representation(model, fitted["selected_parameters"])
                        candidate_heads = copy.deepcopy(assets["heads"])
                        with torch.no_grad():
                            candidate_heads["actor.ltm.weight"] = model.action_head.ltm.weight.detach().cpu().clone()
                            candidate_heads["actor.ltm.bias"] = model.action_head.ltm.bias.detach().cpu().clone()
                            candidate_heads["actor.stm.B"].zero_()
                        evaluated = unit("development", {**settings, "phase": "development"},
                            lambda store, condition=condition, candidate_heads=candidate_heads: evaluate(
                                model, learner(candidate_heads), scorer, store, check,
                                panels=dev_panels, interface="new", condition=condition))
                        pair[condition] = {"fit_unit": fitted_unit, "parameters": fitted["selected_parameters"],
                            "heads": candidate_heads, "evaluation": evaluated, "sources": dataset["sources"]}
                    return pair

                baseline = behavior(incumbent)

                def qualify(pair):
                    result = []
                    for condition, value in pair.items():
                        observed = behavior(value["evaluation"])["initial_A"]
                        reference = baseline["initial_A"]
                        if (observed["successes"] >= reference["successes"]
                                and observed["mean_return"] >= reference["mean_return"] - 2.):
                            result.append(condition)
                    return result

                candidates = fit_pair(.001, 12, "adam001-12")
                qualified = qualify(candidates)
                if "repair_planned" not in state:
                    state["repair_planned"] = max_hours * 3600 - elapsed() > 2.5 * 3600
                    progress(force=True)
                if state["repair_planned"]:
                    # V2 retained capability but weak directional validation
                    # called for a matched lower-rate fit on the same histories.
                    repaired = fit_pair(.0003, 60, "direction-repair-adam0003-60")
                    def score(pair):
                        fit = pair["G"]["fit_unit"]
                        curve = next(c for c in fit["curves"] if c["epoch"] == fit["selected_epoch"])
                        return (len(qualify(pair)), -curve["validation_kl"],
                                behavior(pair["G"]["evaluation"])["moderate_A"]["mean_return"])
                    old_score, new_score = score(candidates), score(repaired)
                    accepted_repair = new_score > old_score
                    decision = {"stage": "7C", "reason": "V2 fixed-image left/right responses nearly coincide; held-out turning agreement is low.",
                        "repair": "matched lower Adam rate and longer maximum fitting allowance on unchanged data", "accepted": accepted_repair,
                        "selection_basis": "preserved initial capability, then coached validation KL, then moderate-A development return"}
                    if decision not in state["decisions"]:
                        state["decisions"].append(decision)
                    if accepted_repair:
                        candidates, qualified = repaired, qualify(repaired)
                    stabilized = fit_pair(.0001, 120, "stable-batch64-adam0001-120",
                                          batch_size=64, min_epochs=40, patience=20)
                    accept_stable = score(stabilized) > score(candidates)
                    decision = {"stage": "7C", "reason": "Batch-16 validation oscillates and patience stops before a long fitting allowance is used.",
                        "repair": "matched batch64 Adam .0001; max120/min40/patience20; same data and equal-history objective",
                        "accepted": accept_stable,
                        "selection_basis": "preserved initial capability, then coached validation KL, then moderate-A development return"}
                    if decision not in state["decisions"]:
                        state["decisions"].append(decision)
                    if accept_stable:
                        candidates, qualified = stabilized, qualify(stabilized)
                if stage == "development":
                    state["status"] = "development_complete"
                    progress(force=True, final=True)
                    return {"status": state["status"]}
                if reviewed and any(reviewed["candidate_units"][condition] != candidates[condition]["fit_unit"]["unit_path"]
                                    for condition in ("U", "G")):
                    raise ValueError("selected fitting protocol differs from frozen development review")
                selection = unit("selection", {}, lambda store: {"qualified": qualified,
                    "candidate_units": {k: v["fit_unit"]["unit_path"] for k, v in candidates.items()},
                    "baseline": baseline, "observed": {k: behavior(v["evaluation"]) for k, v in candidates.items()},
                    "fresh_decisions_frozen": True, "handoff_review": reviewed,
                    "handoff_approved": reviewed.get("approved_conditions", qualified),
                    "qualification": "Initial-A retention screen, not complete steering readiness; no equivalence or sample savings claim."})
                if not qualified:
                    state["status"] = "development_repairs_needed"
                    progress(force=True, final=True)
                    return {"status": state["status"], "selection": selection}
                fresh_panels = [{"environment": env, "seeds": [seed(f"fresh:{env}:{i}") for i in range(8)]}
                                for env in ("initial_A", "moderate_A")]
                fresh_results = {}
                for condition in ("I", "U", "G"):
                    params = incumbent_parameters if condition == "I" else candidates[condition]["parameters"]
                    heads = assets["heads"] if condition == "I" else candidates[condition]["heads"]
                    restore_representation(model, params)
                    fresh_results[condition] = unit("fresh", {"condition": condition, "phase": "fresh"},
                        lambda store, condition=condition, heads=heads: evaluate(model, learner(heads), scorer, store, check,
                            panels=fresh_panels, interface="new", condition=condition, phase="fresh"))
                from numerical_experiment.picar_head_awac.initialization import fit as fit_critics
                from numerical_experiment.picar_coaching.initialization import initial_fisher
                exported = []
                fresh_baseline = behavior(fresh_results["I"])["initial_A"]
                for condition in qualified:
                    if reviewed and condition not in reviewed["approved_conditions"]:
                        state["decisions"].append({"condition": condition,
                            "reason": "Withheld from ready-for-online export by frozen development review; fresh outcomes do not override it."})
                        continue
                    fresh_behavior = behavior(fresh_results[condition])["initial_A"]
                    if fresh_baseline["successes"] > 0 and fresh_behavior["successes"] == 0:
                        state["decisions"].append({"condition": condition, "reason": "Fresh capability collapsed; no ready handoff."})
                        continue
                    candidate = candidates[condition]
                    restore_representation(model, candidate["parameters"])
                    prepared_unit = unit("features", {"condition": condition}, lambda store:
                        head_features(model, candidate["sources"], store, check, candidate["fit_unit"]["unit_path"]))
                    prepared = load_state(prepared_unit["unit_path"])
                    actor_before = {k: v.clone() for k, v in candidate["heads"].items() if k.startswith("actor.")}
                    def critic_fit(store):
                        fitted = fit_critics(prepared, store, check, "cpu")
                        for name, value in actor_before.items():
                            if not torch.equal(fitted["selected_heads"][name], value):
                                raise ValueError("critic initialization changed accepted actor")
                        return {"curves": fitted["curves"], "actor_preserved": True}
                    critics_unit = unit("initial_fit", {"condition": condition}, critic_fit)
                    fitted = load_state(critics_unit["unit_path"])
                    fisher = unit("initial_archive", {"condition": condition}, lambda store:
                        initial_fisher(fitted, prepared["train"], assets["recipe"], store, check))
                    exported.append({"condition": condition, "representation": candidate["fit_unit"]["unit_path"],
                        "heads": critics_unit["unit_path"], "archive": fisher["unit_path"],
                        "features": prepared_unit["unit_path"], "ready_for_online": True,
                        "readiness_scope": reviewed.get("checks", {}).get(condition, "Development-screened initialization")})
                def audit(store):
                    checked = [receipt(Path(p)) for p in state["completed"]]
                    for name, expected in identity["sources"].items():
                        if sha256_file(PROJECT / name) != expected:
                            raise ValueError("scientific source changed")
                    return {"passed": True, "receipts": checked, "exports": exported, "handoff_review": reviewed,
                        "theory_unchanged": sha256_file(PROJECT / "mathematical_overview.ipynb") == identity["theory_sha256"],
                        "new_online_observations": 0}
                audited = unit("final_audit", {}, audit)
                state["status"] = "completed"
                state["planned_units"] = len(state["completed"])
                state["forecast"] = {"remaining_hours": [0., 0.]}
                progress(force=True, final=True)
                result = {"status": state["status"], "charged_seconds": elapsed(),
                    "completed": state["completed"], "exports": exported, "audit": audited["unit_path"],
                    "decisions": state["decisions"], "handoff_review": reviewed}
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
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--rank-source", type=Path, default=RANK_SOURCE)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--stage", choices=("software", "restore", "teacher", "development", "all"), default="all")
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--prior-attempt", type=Path)
    parser.add_argument("--reuse-development", type=Path)
    parser.add_argument("--handoff-review", type=Path)
    args = parser.parse_args()
    if args.command == "status":
        print((args.output / "progress.json").read_text())
    elif args.command == "stop":
        _atomic_bytes(args.output / "STOP", b"operator requested checkpoint\n")
    elif args.command == "report":
        from .report import build_notebook
        build_notebook(args.output.resolve(), NOTEBOOK, base_notebook=args.output.resolve() / "history.ipynb")
    else:
        if args.clear_stop:
            (args.output / "STOP").unlink(missing_ok=True)
        print(canonical_json(run(args.output, args.source, args.rank_source, model_path=args.model_path,
            offline=args.offline, resume=args.resume, stage=args.stage, max_hours=args.max_hours,
            prior_attempt=args.prior_attempt, reuse_development=args.reuse_development,
            handoff_review=args.handoff_review)), flush=True)
