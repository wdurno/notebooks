"""Bounded Fix7 development-only language contrasts on sealed validation pixels.

Run only after ``picar_initialization_repair --stage development`` exits. This
diagnostic acquires no observations, fits nothing, and never charges the parent
ledger. The caller owns charging its cumulative ``active_seconds`` exactly once.
The real loader uses the campaign's frozen Qwen path; unit tests replace only
that loader with a tiny CPU model.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
from dataclasses import asdict
import fcntl
import hashlib
import io
import json
from pathlib import Path
import time

import torch

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.fix2_data import TASK
from numerical_experiment.picar.models import QWEN_MODEL_ID, QWEN_REVISION, batch_digest
from numerical_experiment.picar.runtime import StopController, sha256_file
from numerical_experiment.picar.storage import FrameStore, RunStore, _atomic_bytes
from numerical_experiment.picar_coaching.initialization import (
    representation_parameters, restore_representation,
)
from numerical_experiment.picar_head_awac.data import apply_parameters, unpack_history
from numerical_experiment.picar_head_rank.reuse import load_state, receipt, verify_file
from numerical_experiment.picar_initialization_repair.config import OUTPUT, PROJECT, seed
from numerical_experiment.picar_initialization_repair.numerics import _assert_neutral, _digest, load_distillation
from numerical_experiment.picar_initialization_repair.sources import resolve
from src.robotics.actions import ACTION_NAMES, Calibration


VERSION = "fix7-fixed-image-language-probe-v1"
PROBE_METRIC_SCHEMA_VERSION = 1
SELECTION_NAME = "original-validation-language-probe-v1"
SELECTION_SEED = seed(SELECTION_NAME)
CUES = {
    "none": None,
    "left": "Steer left while driving forward.",
    "right": "Steer right while driving forward.",
    "straighten": "Straighten the steering and drive forward.",
}
COVARIATES = ("images", "executed_actions", "elapsed", "start_time",
              "episode_deadline", "decision_time")
QUALIFICATION = ("Descriptive fixed-history language sensitivity on original validation data, "
                 "not fresh assessment or evidence of visual navigation; no automatic quality gate.")


def select_histories(records):
    """Named hash ordering, independent of source order and model outcomes."""
    original = [r for r in records if r.get("origin") == "original"]
    if any(type(r.get("validation")) is not bool for r in original):
        raise ValueError("original history split must be an explicit validation bool")
    if len({r["id"] for r in original}) != len(original):
        raise ValueError("duplicate original history IDs")
    training_episodes = {r["episode_id"] for r in original if not r["validation"]}
    valid = [r for r in original if r["validation"]]
    if training_episodes & {r["episode_id"] for r in valid}:
        raise ValueError("original validation episodes overlap training")
    if len(valid) < 3:
        raise ValueError("three original validation histories are required")
    return sorted(valid, key=lambda r: (
        hashlib.sha256(f"{SELECTION_SEED}:{r['id']}".encode()).hexdigest(), r["id"]))[:3]


def cue_history(history, cue, history_id):
    """Change language only; a new correction becomes visible at the last decision."""
    if cue not in CUES:
        raise ValueError("unknown diagnostic cue")
    batch = copy.deepcopy(history)
    latest = float(batch["decision_time"][0, -1])
    batch["contexts"] = [[{"text": TASK, "issued_at": 0.}]]
    cue_id = f"diagnostics/language-probe-v1/{history_id}/{cue}"
    if CUES[cue] is not None:
        batch["contexts"][0].append({"text": CUES[cue], "issued_at": latest})
    batch["status_events"] = [[]]
    # These IDs are bookkeeping only: render_context/batch_digest ignore them.
    batch["coaching_instruction_ids"] = [[] if cue == "none" else [cue_id]]
    return batch


@contextmanager
def _development_campaign(campaign):
    # A shared, read-only lock excludes the live parent writer without touching
    # its configuration, progress, journal, or active-time accounting.
    with (campaign / "orchestration/.writer.lock").open("rb") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("wait for --stage development to exit before probing") from exc
        progress = json.loads((campaign / "progress.json").read_text())
        if progress.get("status") != "development_complete" or progress.get("active_unit"):
            raise ValueError("probe requires an idle development_complete campaign")
        yield


def _inputs(campaign):
    config_path = campaign / "orchestration/config.json"
    config = json.loads(config_path.read_text())
    for name, expected in config["sources"].items():
        if sha256_file(PROJECT / name) != expected:
            raise ValueError("campaign scientific source changed: " + name)
    assets = resolve(config["source"], config["rank_source"])
    dataset_paths, fits = [], []
    receipts = dict(assets["receipts"])
    paths = [marker.parent for marker in sorted((campaign / "units").glob("*/COMPLETED"))]
    reuse_path = campaign / "reused_units.json"
    if reuse_path.exists():
        for row in json.loads(reuse_path.read_text())["units"]:
            if receipt(row["path"]) != row["receipt"]:
                raise ValueError("reused development receipt changed")
            paths.append(Path(row["path"]))
    for path in paths:
        summary = json.loads((path / "summary.json").read_text())
        operation = summary.get("operation")
        if operation not in {"original_dataset", "distillation", "software"}:
            continue
        receipts[str(path)] = receipt(path)
        if operation == "original_dataset":
            dataset_paths.append(path)
        elif operation == "distillation":
            settings = summary["settings"]
            if settings["condition"] not in {"U", "G"} or not settings.get("protocol"):
                raise ValueError("unrecognized sealed distillation condition/protocol")
            fits.append({"path": str(path), "condition": settings["condition"],
                         "protocol": settings["protocol"], "settings": settings,
                         "selected_epoch": summary["selected_epoch"]})
    if len(dataset_paths) != 1 or {f["condition"] for f in fits} != {"U", "G"}:
        raise ValueError("require one sealed original_dataset and sealed U/G distillations")
    dataset = load_state(dataset_paths[0])
    if not dataset.get("done"):
        raise ValueError("sealed original_dataset is incomplete")
    records = select_histories(dataset["records"])
    return config, assets, dataset_paths[0], records, fits, receipts


def _load_model(model_path, offline):
    """Same pinned loader, architecture and normalization as the frozen campaign."""
    from numerical_experiment.picar.models import load_qwen_model
    from numerical_experiment.picar_phase2_rescue.model import NormalizedStudent
    from numerical_experiment.picar_reward_repair.config import MODEL_SEED, NORMALIZATION

    raw = load_qwen_model(**({"model_path": Path(model_path)} if model_path else {}),
        local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
        hidden_size=64, context_length=4, return_bins=161, min_pixels=56*56,
        max_pixels=19200, max_tokens=2048).eval()
    raw.encoder.enable_prefix_cache = True
    return NormalizedStudent(raw, mode=NORMALIZATION, eps=1e-6).eval()


def _restore_model(assets, model_path, offline):
    model = _load_model(model_path, offline)
    apply_parameters(model, {"parameters": assets["parameters"]})
    for module in (model.projection, model.recurrent, model.action_head, model.return_head):
        module.cpu()
    model.requires_grad_(False).eval()
    actual = representation_parameters(model)
    if _digest(actual) != _digest({n: assets["parameters"][n] for n in actual}):
        raise ValueError("incumbent restoration differs from saved source tensors")
    source_summary = json.loads((Path(assets["paths"]["source_features"]) / "summary.json").read_text())
    expected = source_summary.get("runtime", {}).get("checkpoint_manifest")
    if expected is not None and model.encoder.provenance.get("checkpoint_manifest") != expected:
        raise ValueError("frozen model checkpoint differs from incumbent source")
    return model


def _representation_digest(model):
    return _digest({"parameters": representation_parameters(model),
                    "buffers": {n: v for n, v in model.named_buffers()
                                if not n.startswith("encoder.")}})


def _evaluate(model, batch, semantic):
    with torch.no_grad():
        output, (hidden, _) = model._run(batch, semantic)
        logits = output["action_mean"].detach().cpu().reshape(-1)
    if logits.shape != (7,) or not torch.isfinite(logits).all() or not torch.isfinite(hidden).all():
        raise ValueError("expected seven finite actor logits and finite recurrent features")
    probabilities = torch.cat((logits, logits.new_zeros(1))).softmax(-1)
    controls = Calibration().map_distribution(probabilities.tolist())
    return {"logits": logits.tolist(), "probabilities": probabilities.tolist(),
            "controls": asdict(controls), "steer_degrees": float(controls.steering_rad * 180 / torch.pi),
            "drive_mps": controls.drive_mps,
            "dominant_action": ACTION_NAMES[int(probabilities.argmax())]}, hidden.detach().cpu()


def _contrasts(rows):
    """Signed response and amplitude are continuous; booleans are descriptive only."""
    result = []
    for start in range(0, len(rows), len(CUES)):
        group = rows[start:start + len(CUES)]
        if len(group) != len(CUES):
            continue
        by_cue = {row["cue"]: row for row in group}
        none, left, right, straight = (by_cue[c]["steer_degrees"] for c in CUES)
        result.append({**{k: group[0][k] for k in ("candidate", "condition", "protocol", "history_id")},
            "left_minus_none_degrees": left - none,
            "right_minus_none_degrees": right - none,
            "right_minus_left_degrees": right - left,
            "response_amplitude_degrees": max(left, right, straight, none) - min(left, right, straight, none),
            "straightening_abs_reduction_degrees": abs(none) - abs(straight),
            "left_has_negative_steering": left < 0., "right_has_positive_steering": right > 0.,
            "left_moves_negative_from_none": left < none, "right_moves_positive_from_none": right > none,
            "straightening_reduces_abs_steering": abs(straight) < abs(none),
            "straightening_abs_steer_degrees": abs(straight),
            "dominant_action_changes": sum(r["dominant_action"] != by_cue["none"]["dominant_action"]
                                            for r in group[1:])})
    return result


def _write_rows(store, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({k: canonical_json(v) if isinstance(v, (dict, list)) else v
                     for k, v in row.items()} for row in rows)
    data = buffer.getvalue().encode()
    store._write_root("probe_rows.csv", data)
    return {"file": "probe_rows.csv", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _output_root(campaign, output):
    root = Path(output).resolve() if output else campaign / "diagnostics/language-probe-v1"
    if root == campaign or root.is_relative_to(campaign / "units") or root.is_relative_to(campaign / "orchestration"):
        raise ValueError("probe output must be separate from parent units/orchestration")
    return root


def run(campaign, output=None, model_path=None, offline=False, resume=False):
    """Probe I plus every sealed U/G fit, 3 histories x 4 cues each, with no fitting.

    ``output`` is an independent journal RunStore, never a campaign unit. Stop
    requests commit at row boundaries; resume fixes the input inventory and row
    order. New fits or changed helper bytes require a new output version.
    """
    campaign = Path(campaign).resolve()
    root = _output_root(campaign, output)
    producer = Path(__file__).read_bytes()
    producer_sha = hashlib.sha256(producer).hexdigest()
    # A completed diagnostic can be read even after the parent advances to fresh
    # assessment. No model load, source journal resume, or artifact write occurs.
    if resume and (root / "COMPLETED").exists():
        config = json.loads((root / "config.json").read_text())
        if (config["campaign"] != str(campaign) or config["helper_sha256"] != producer_sha
                or (model_path is not None and config["model_path"] != str(Path(model_path).resolve()))):
            raise ValueError("completed probe identity differs")
        with RunStore(root, config, resume=True, checkpoint_policy="journal-v1") as store:
            summary = json.loads((root / "summary.json").read_text())
            if sha256_file(root / "producer.py") != config["helper_sha256"]:
                raise ValueError("archived helper checksum mismatch")
            if sha256_file(root / "probe_rows.csv") != summary["rows_artifact"]["sha256"]:
                raise ValueError("probe row checksum mismatch")
            return summary
    with _development_campaign(campaign):
        started = time.monotonic()
        parent_config, assets, dataset, records, fits, receipts = _inputs(campaign)
        parent_pointer = json.loads((campaign / "orchestration/CURRENT.json").read_text())
        transaction = campaign / "orchestration/transactions" / parent_pointer["commit_id"]
        verify_file(transaction / "manifest.json", parent_pointer["manifest"])
        parent_manifest = json.loads((transaction / "manifest.json").read_text())
        verify_file(transaction / "state.pt", parent_manifest["recovery_state"])
        old_config = root / "config.json"
        if resume and old_config.exists() and model_path is None:
            model_path = json.loads(old_config.read_text())["model_path"]
        model_path = model_path or parent_config.get("model_path")
        model_path = str(Path(model_path).resolve()) if model_path else None
        identity = {"version": VERSION, "probe_metric_schema_version": PROBE_METRIC_SCHEMA_VERSION,
            "campaign": str(campaign), "campaign_config_sha256": sha256_file(campaign / "orchestration/config.json"),
            "parent_checkpoint": parent_pointer,
            "source_receipts": receipts, "scientific_fingerprints": parent_config["sources"],
            "helper_sha256": producer_sha, "model_path": model_path,
            "model_id": QWEN_MODEL_ID, "model_revision": QWEN_REVISION,
            "selection": {"name": SELECTION_NAME, "seed": SELECTION_SEED,
                "rule": "lowest sha256(seed:id), original validation only", "count": 3,
                "history_ids": [r["id"] for r in records]},
            "fits": fits, "cues": CUES, "calibration": asdict(Calibration()),
            "new_training_observations": 0, "qualification": QUALIFICATION}
        stop = StopController(root)
        stop.install()
        try:
            with RunStore(root, identity, resume=resume, checkpoint_policy="journal-v1") as store:
                state = store.load_checkpoint(trusted=True) or {
                    "cursor": 0, "rows": [], "semantic": {}, "neutral_hidden": {},
                    "active_seconds": 0., "probe_seconds": 0., "representations": {},
                    "producer_bytes": producer, "new_training_observations": 0}
                previous_seconds = state["active_seconds"]
                candidates = [{"path": None, "condition": "I", "protocol": "incumbent"}] + fits
                jobs = [(candidate, record, cue) for candidate in candidates for record in records for cue in CUES]
                if state["cursor"] != len(state["rows"]) or state["cursor"] > len(jobs):
                    raise ValueError("invalid probe journal cursor")
                if state["producer_bytes"] != producer:
                    raise ValueError("probe producer bytes differ")
                store._write_root("producer.py", producer)
                store._write_root("parent_checkpoint_manifest.json", (transaction / "manifest.json").read_bytes())
                store._write_root("parent_checkpoint_state.pt", (transaction / "state.pt").read_bytes())

                def save(status, metrics=()):
                    state["active_seconds"] = previous_seconds + time.monotonic() - started
                    store.checkpoint(state, metrics=metrics, progress={
                        "version": VERSION, "status": status, "cursor": state["cursor"], "total": len(jobs),
                        "active_seconds": state["active_seconds"], "probe_seconds": state["probe_seconds"],
                        "new_training_observations": 0})

                def check():
                    if stop.check():
                        raise InterruptedError("probe checkpointed; resume with --resume --clear-stop")

                try:
                    save("running")
                    check()
                    model = _restore_model(assets, model_path, offline)
                    state["model_provenance"] = copy.deepcopy(model.encoder.provenance)
                    reference = next(model.projection.parameters())
                    state["numerics"] = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "representation_device": str(reference.device), "representation_dtype": str(reference.dtype),
                        "encoder_device": str(next(model.encoder.parameters()).device),
                        "encoder_compute_policy": model.encoder.provenance.get("compute_policy")}
                    incumbent = representation_parameters(model)
                    frames = FrameStore(dataset / "frames", readonly=True)
                    current = None
                    for index in range(state["cursor"], len(jobs)):
                        check()
                        candidate, record, cue = jobs[index]
                        key = candidate["path"] or "I:incumbent"
                        if current != key:
                            params = incumbent
                            if candidate["path"]:
                                fitted = load_distillation(candidate["path"])
                                if not fitted.get("done"):
                                    raise ValueError("sealed distillation is incomplete")
                                params = fitted["selected_parameters"]
                            restore_representation(model, params)
                            if _digest(representation_parameters(model)) != _digest(params):
                                raise ValueError("restoration differs from selected source tensors")
                            if candidate["path"]:
                                _assert_neutral(model)
                            current = key
                        before = _representation_digest(model)
                        if key in state["representations"] and state["representations"][key] != before:
                            raise ValueError("resumed representation differs")
                        state["representations"][key] = before
                        history = unpack_history(record["history"], frames)
                        batch = cue_history(history, cue, record["id"])
                        covariates = _digest({k: batch[k] for k in COVARIATES})
                        if covariates != _digest({k: history[k] for k in COVARIATES}):
                            raise ValueError("cue changed nonlanguage covariates")
                        input_digest = batch_digest(batch)
                        tick = time.monotonic()
                        semantic_cached = input_digest in state["semantic"]
                        if not semantic_cached:
                            with torch.no_grad():
                                value, _ = model.encoder.inference_features(batch, role="learner")
                            value = value.detach().cpu()
                            if not torch.isfinite(value).all():
                                raise ValueError("nonfinite encoder features")
                            state["semantic"][input_digest] = value
                        semantic = state["semantic"][input_digest]
                        row, hidden = _evaluate(model, batch, semantic)
                        seconds = time.monotonic() - tick
                        if _representation_digest(model) != before:
                            raise ValueError("probe mutated representation tensors")
                        neutral_key = f"{key}:{record['id']}"
                        if cue == "none":
                            state["neutral_hidden"][neutral_key] = hidden
                        baseline_batch = cue_history(history, "none", record["id"])
                        baseline_semantic = state["semantic"][batch_digest(baseline_batch)]
                        semantic_delta = semantic.double() - baseline_semantic.double()
                        hidden_delta = hidden.double() - state["neutral_hidden"][neutral_key].double()
                        row.update(schema_version=PROBE_METRIC_SCHEMA_VERSION, row_id=index,
                            candidate=key, condition=candidate["condition"], protocol=candidate["protocol"],
                            selected_epoch=candidate.get("selected_epoch"),
                            history_id=record["id"], episode_id=record["episode_id"],
                            origin="original", validation=True, cue=cue, cue_text=CUES[cue],
                            diagnostic_cue_ids=batch["coaching_instruction_ids"][0],
                            decision_time=float(batch["decision_time"][0, -1]),
                            covariates_sha256=covariates, input_sha256=input_digest,
                            encoder_delta_l2=float(semantic_delta.norm()),
                            encoder_delta_max=float(semantic_delta.abs().max()),
                            recurrent_delta_l2=float(hidden_delta.norm()),
                            representation_sha256=before, representation_unchanged=True,
                            semantic_cache_hit=semantic_cached, probe_seconds=seconds,
                            new_training_observations=0)
                        state["probe_seconds"] += seconds
                        state["rows"].append(row)
                        state["cursor"] = index + 1
                        save("running", metrics=[{"phase": "language_probe", "condition": candidate["condition"],
                            "step": index, "inference_seconds": seconds, "new_transitions": 0}])
                    check()
                    for name, expected in identity["scientific_fingerprints"].items():
                        if sha256_file(PROJECT / name) != expected:
                            raise ValueError("scientific source changed during probe: " + name)
                    for source_receipt in receipts.values():
                        if receipt(source_receipt["unit"]) != source_receipt:
                            raise ValueError("completed source changed during probe")
                    rows_artifact = _write_rows(store, state["rows"])
                    save("completed")
                    summary = {"version": VERSION, "probe_metric_schema_version": PROBE_METRIC_SCHEMA_VERSION,
                        "status": "completed", "unit_path": str(root), "rows": state["rows"],
                        "row_count": len(state["rows"]), "candidate_count": len(candidates),
                        "contrasts": _contrasts(state["rows"]), "rows_artifact": rows_artifact,
                        "active_seconds": state["active_seconds"], "duration_seconds": state["active_seconds"],
                        "probe_seconds": state["probe_seconds"], "new_training_observations": 0,
                        "source_receipts": receipts, "helper_sha256": producer_sha, "producer": "producer.py",
                        "parent_checkpoint_artifacts": {"manifest": "parent_checkpoint_manifest.json",
                            "state": "parent_checkpoint_state.pt", "pointer": parent_pointer},
                        "scientific_fingerprints": identity["scientific_fingerprints"],
                        "model_provenance": state["model_provenance"], "selection": identity["selection"],
                        "numerics": state["numerics"],
                        "representations": state["representations"], "qualification": QUALIFICATION}
                    store.complete(summary)
                    return summary
                except BaseException as exc:
                    # Reload the durable cursor if checkpoint publication itself
                    # failed; an uncommitted row must not leak into a pause save.
                    committed = store.load_checkpoint(trusted=True)
                    if committed is not None:
                        state = committed
                    state["last_error"] = type(exc).__name__ + ": " + str(exc)
                    save("paused" if isinstance(exc, InterruptedError) else "error")
                    raise
        finally:
            stop.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "status", "stop"), default="run")
    parser.add_argument("--campaign", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    args = parser.parse_args()
    root = _output_root(args.campaign.resolve(), args.output)
    if args.command == "status":
        print((root / "progress.json").read_text())
    elif args.command == "stop":
        if (not (root / "config.json").exists() or (root / "COMPLETED").exists()
                or json.loads((root / "config.json").read_text()).get("version") != VERSION):
            raise ValueError("stop requires an existing incomplete probe")
        _atomic_bytes(root / "STOP", b"operator requested row-boundary checkpoint\n")
    else:
        if args.clear_stop and not (root / "COMPLETED").exists():
            (root / "STOP").unlink(missing_ok=True)
        summary = run(args.campaign, args.output, args.model_path, args.offline, args.resume)
        print(canonical_json({k: summary[k] for k in ("status", "unit_path", "active_seconds",
                                                     "probe_seconds", "new_training_observations")}))


if __name__ == "__main__":
    main()
