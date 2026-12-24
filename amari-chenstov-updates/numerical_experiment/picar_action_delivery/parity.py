"""Frozen-input and complete-window runtime probes; never train or admit data."""

import copy
import json
import time

import torch

from numerical_experiment.picar_alignment_coverage.model import CoverageEncoder, CoverageStudent
from numerical_experiment.picar.models import batch_digest
from numerical_experiment.picar_head_rank.reuse import load_state
from numerical_experiment.picar_head_awac.data import unpack_history
from numerical_experiment.picar.storage import FrameStore
from numerical_experiment.picar_stm_shape.model import create_learner
from numerical_experiment.picar_head_awac.learner import Recipe
from src.robotics.actions import Calibration
from .config import seed, PREVIOUS


LIMITS = {"actor_max": .125, "critic_max": .125,
          "feature_max": .00001,
          "steering_max_rad": .005, "drive_max_mps": .002,
          "feature_relative_l2": float(torch.finfo(torch.bfloat16).eps),
          "feature_relative_max": 2*float(torch.finfo(torch.bfloat16).eps),
          "initial_fisher_factor_relative": .02,
          "initial_fisher_diagonal_relative": .02,
          "joint_predictive_kl_max": .005}


def feature_errors(old, new):
    old, new = old.float(), new.float()
    delta = new-old
    return {"feature_max": float(delta.abs().max()),
            "feature_relative_l2": float(delta.norm()/old.norm().clamp_min(1e-12)),
            "feature_relative_max": float(delta.abs().max()/old.abs().max().clamp_min(1e-12))}


def predictive_kl(old, new):
    """Same frozen Gaussian likelihood, not a new Fisher estimand.

    Actor and both critics have variance 16 in this experiment. The maximum
    per-history conditional KL is measured at identical conditioning actions.
    """
    return float(sum((old[k]-new[k]).square().reshape(len(old[k]), -1).sum(-1)
                     for k in ("mean", "q1", "q2")).max()/32)


def fisher_factor(learner, hidden):
    """Conditional Gaussian Fisher factor in the existing LTM coordinate chart."""
    def means(vector):
        output = learner.coordinates.predict(vector, hidden, hidden.new_zeros((len(hidden), 7)))
        return torch.cat([output[k].reshape(-1) for k in ("mean", "q1", "q2")])
    jacobian = torch.func.jacrev(means)(learner.vector)
    return jacobian[:, learner.ltm]/4


def fisher_errors(old, new):
    old_diagonal, new_diagonal = old.square().sum(0), new.square().sum(0)
    return {"initial_fisher_factor_relative": float((new-old).norm()/old.norm().clamp_min(1e-12)),
            "initial_fisher_diagonal_relative": float((new_diagonal-old_diagonal).norm()
                                                       /old_diagonal.norm().clamp_min(1e-12))}


def source_histories(source_root, *, maximum=12):
    """Use one bounded sealed source episode, never replay its old journal."""
    unit = source_root/"units/development-26497be7fbfb"
    state = load_state(unit)
    frames = FrameStore(unit/"frames", readonly=True)
    result = []
    for episode in state["episodes"][:3]:
        payload = torch.load(episode["episode_artifact"], weights_only=True, map_location="cpu")
        for row in payload["rows"]:
            if row.get("history"):
                result.append(unpack_history(row["history"], frames))
                if len(result) >= maximum:
                    break
        if len(result) >= maximum:
            break
    # The first pilot exposed late-episode context costs absent from the old
    # short input panel. Include its saved physical histories, read-only.
    failed = source_root.parent/"action-delivery-fix12-v1/units"
    for candidate in sorted(failed.glob("readiness-*/episodes/*.pt"))[:1]:
        payload = torch.load(candidate, weights_only=True, map_location="cpu")
        frames = FrameStore(candidate.parent.parent/"frames", readonly=True)
        late = [r for r in payload["rows"] if r.get("history")][-4:]
        result.extend(unpack_history(r["history"], frames) for r in late)
    return result


def run(source, source_root, model, store, check, *, previous_root=PREVIOUS):
    """Measure and seal max output discrepancies against unchanged legacy code."""
    from .encoder import DeliveryEncoder
    if not isinstance(model.encoder, DeliveryEncoder):
        raise TypeError("expected repaired encoder")
    legacy = CoverageEncoder(model.encoder.base).eval()
    reference = CoverageStudent(legacy)
    for name in ("visual_projection", "guidance_projection", "recurrent", "action_head"):
        reference.get_submodule(name).load_state_dict(model.get_submodule(name).state_dict())
    reference.eval().requires_grad_(False)
    histories = source_histories(source_root)
    if not histories:
        raise ValueError("no sealed source inputs for parity")
    full = next(h for h in histories if h["images"].shape[1] == 4)
    now = float(full["decision_time"][0, -1])
    for cue, expired in (("steer left", False), ("steer right", False), ("stop driving", True)):
        modified = copy.deepcopy(full)
        event = {"text": "For the next action, " + cue + ".", "issued_at": max(0., now-.1)}
        if expired:
            event["completed_at"] = now
        modified["contexts"][0].append(event)
        histories.append(modified)
    cfg = Recipe(**source["recipe"])
    learner = create_learner(source, "H1", cfg, seed("parity"))
    learners = [("initialization", learner)]
    for path in sorted((previous_root/"units").glob("trajectory-*/summary.json")):
        summary = json.loads(path.read_text())
        settings = summary["settings"]
        if settings["phase"] == "assessment":
            fitted = create_learner(source, settings["shape"], Recipe(**settings["recipe"]), seed("parity"))
            fitted.load_state_dict(load_state(path.parent)["learner"])
            learners.append((f"{settings['condition']}:{settings['replica']}", fitted))
    # Fixed tolerances are declared before measuring; control agreement is
    # reported alongside intermediate quantized floating-point discrepancies.
    limits = dict(LIMITS)
    corpus = [batch_digest(history) for history in histories]
    state = store.load_checkpoint(trusted=True) or {"rows": [], "limits": limits, "history_hashes": corpus}
    if state["limits"] != limits:
        raise ValueError("parity tolerances changed during resume")
    if state["history_hashes"] != corpus:
        raise ValueError("saved parity inputs changed during resume")
    for index, history in enumerate(histories[len(state["rows"]):], len(state["rows"])):
        old, new, warm = [], [], []
        timing = {}
        for label, encoder in (("legacy", legacy), ("repaired", model.encoder)):
            from .weights import enable
            enable(model.encoder.base, label == "repaired")
            encoder.clear_caches()
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.no_grad():
                value = encoder(history)
                network = reference if label == "legacy" else model
                hidden = network._run(history, value)[1][0]
                output = {name: fitted.coordinates.predict(fitted.vector, hidden,
                    torch.zeros((len(hidden), 7))) for name, fitted in learners}
            torch.cuda.synchronize()
            timing[label+"_seconds"] = time.monotonic()-started
            (old if label == "legacy" else new).extend((value, hidden, output))
            if label == "repaired":
                # Re-evaluate the final token against a populated causal KV
                # prefix. A cold-only comparison would conceal GEMM/GEMV
                # rounding differences introduced by valid prefix reuse.
                encoder.rows.clear()
                with torch.no_grad():
                    value = encoder(history)
                    hidden = model._run(history, value)[1][0]
                    output = {name: fitted.coordinates.predict(fitted.vector, hidden,
                        torch.zeros((len(hidden), 7))) for name, fitted in learners}
                warm.extend((value, hidden, output))
        errors = []
        for name, _ in learners:
            for variant, comparison in (("cold", new), ("warm", warm)):
                controls = []
                for entry in (old, comparison):
                    logits = entry[2][name]["mean"][0]
                    controls.append(Calibration().map_distribution(torch.cat((logits, logits.new_zeros(1))).softmax(-1)))
                errors.append({"checkpoint": name, "cache": variant,
                    "actor_max": float((old[2][name]["mean"]-comparison[2][name]["mean"]).abs().max()),
                    "critic_max": max(float((old[2][name][k]-comparison[2][name][k]).abs().max()) for k in ("q1", "q2")),
                    "joint_predictive_kl_max": predictive_kl(old[2][name], comparison[2][name]),
                    "steering_max_rad": abs(controls[0].steering_rad-controls[1].steering_rad),
                    "drive_max_mps": abs(controls[0].drive_mps-controls[1].drive_mps)})
        feature = [feature_errors(old[0], entry[0]) for entry in (new, warm)]
        old_factor = fisher_factor(learner, old[1])
        fisher = [fisher_errors(old_factor, fisher_factor(learner, entry[1])) for entry in (new, warm)]
        row = {"index": index, "input_sha256": corpus[index], "history_length": history["images"].shape[1],
            **{k: max(e[k] for e in feature) for k in feature[0]},
            "hidden_max": max(float((old[1]-entry[1]).abs().max()) for entry in (new, warm)),
            **{k: max(e[k] for e in errors) for k in limits if not k.startswith(("feature_", "initial_fisher_"))},
            **{k: max(e[k] for e in fisher) for k in fisher[0]},
            "checkpoint_errors": errors, **timing}
        row["passed"] = all(row[k] <= limit for k, limit in limits.items())
        state["rows"].append(row)
        store.checkpoint(state, progress={"stage": "frozen-input parity", "n": len(state["rows"]), "total": len(histories)})
        check()
    return {"passed": all(r["passed"] for r in state["rows"]), "rows": state["rows"],
            "limits": limits, "new_training_observations": 0,
            "history_hashes": corpus,
            "precision": "inherited model compute policy; no dtype change",
            "rounding_contract": "BF16-aware feature error, <=sigma/32 per head coordinate; joint KL <=.005 nats",
            "initialization_reused": True}
