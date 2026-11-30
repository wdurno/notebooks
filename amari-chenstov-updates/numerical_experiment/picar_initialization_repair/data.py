"""Versioned frozen-feature preparation with the original episode split intact."""

import copy
import hashlib

import torch

from numerical_experiment.picar.models import batch_digest
from numerical_experiment.picar_head_awac.data import unpack_history
from numerical_experiment.picar_head_awac.model import FrozenFeatures
from .config import seed
from .sources import validate_union


def new_records(collected, condition):
    result = []
    for source in collected["initial_records"]:
        record = copy.deepcopy(source)
        split_episode = "fix7/new/" + record["episode_id"]
        digest = hashlib.sha256(f"{seed('new_episode_split')}:{split_episode}".encode()).digest()
        record.update(id=f"fix7/{condition}/" + record["id"], episode_id=split_episode,
                      validation=int.from_bytes(digest[:8], "big") % 5 == 0, origin="new")
        result.append(record)
    validate_union(result)
    return result


def distillation_features(model, sources, store, check):
    """Sources are (records, read-only frame store); order is fixed original then new."""
    rows = [(record, frames) for records, frames in sources for record in records]
    validate_union([r for r, _ in rows])
    state = store.load_checkpoint(trusted=True) or {"records": [], "cursor": 0}
    for record, frames in rows[state["cursor"]:]:
        history = unpack_history(record["history"], frames)
        with torch.no_grad():
            semantic, _ = model.encoder.inference_features(history, role="learner")
        output = {k: copy.deepcopy(v) for k, v in record.items()
                  if k not in {"feature", "next_feature", "history", "next_history"}}
        output.update(semantic=semantic.detach().cpu(), controls=history["executed_actions"].cpu(),
                      elapsed=history["elapsed"].cpu(), history_digest=batch_digest(history))
        state["records"].append(output)
        state["cursor"] += 1
        store.checkpoint(state, progress={"stage": "frozen semantic features", "n": state["cursor"], "total": len(rows)})
        check()
    return {**validate_union(state["records"]), "frozen_encoder": True,
            "original_histories": sum(r["origin"] == "original" for r in state["records"]),
            "new_histories": sum(r["origin"] == "new" for r in state["records"])}


def head_features(model, sources, store, check, identity):
    rows = [(record, frames) for records, frames in sources for record in records]
    validate_union([r for r, _ in rows])
    features = FrozenFeatures(model, identity)
    state = store.load_checkpoint(trusted=True) or {"train": [], "validation": [], "cursor": 0}
    for record, frames in rows[state["cursor"]:]:
        history = unpack_history(record["history"], frames)
        nxt = unpack_history(record["next_history"], frames)
        value = {k: copy.deepcopy(record[k]) for k in
                 ("id", "episode_id", "reward", "return", "discount", "arrival", "visits")}
        with torch.no_grad():
            feature = features(history)
            value.update(feature=feature, next_feature=features(nxt),
                         action=model.action_head(feature[None])[0].cpu())
        # Critic covariates are the recorded behavior action, not a relabeled one.
        value["action"] = copy.deepcopy(record["action"])
        state["validation" if record["validation"] else "train"].append(value)
        state["cursor"] += 1
        state["source_parameters"] = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                                      if n.startswith("action_head.")}
        store.checkpoint(state, progress={"stage": "accepted recurrent features", "n": state["cursor"], "total": len(rows)})
        check()
    return {"train_count": len(state["train"]), "validation_count": len(state["validation"]),
            "initial_pi_used": False}


def parity(model, assets, records, frames, store, check):
    """Declare tolerances before inference; compare saved and no-cue outputs."""
    from numerical_experiment.picar_head_awac.model import Heads
    from src.robotics.actions import Calibration
    state = store.load_checkpoint(trusted=True) or {"cursor": 0, "rows": [],
        "tolerances": {"feature_atol": .0003, "feature_rtol": .003,
                       "actor_atol": .001, "actor_rtol": .003,
                       "no_cue_atol": 0., "no_cue_rtol": 0.}}
    tol = state["tolerances"]
    heads = Heads()
    heads.load_state_dict(assets["heads"])
    # Include time-separated histories from both episode-level splits.
    indices = sorted(set([0, len(records) - 1] + [int(i * (len(records) - 1) / 11) for i in range(12)]))
    features = FrozenFeatures(model, "incumbent-original-path")
    for index in indices[state["cursor"]:]:
        record = records[index]
        raw = unpack_history(record["history"], frames)
        with torch.no_grad():
            value = features(raw)
            actual = heads.actor(value)
            expected = heads.actor(record["feature"])
            representation_actor = model.action_head(value)
            new = copy.deepcopy(raw)
            new["coaching_instruction_ids"] = [[]]
            if batch_digest(raw) != batch_digest(new):
                raise ValueError("empty coaching metadata changed the cache/input identity")
            same = features(new)
        feature_error = float((value - record["feature"]).abs().max())
        actor_error = float((actual - expected).abs().max())
        if not torch.allclose(value, record["feature"], atol=tol["feature_atol"], rtol=tol["feature_rtol"]):
            raise ValueError(f"saved incumbent feature mismatch: {feature_error}")
        if not torch.allclose(actual, expected, atol=tol["actor_atol"], rtol=tol["actor_rtol"]):
            raise ValueError(f"saved incumbent actor mismatch: {actor_error}")
        if not torch.equal(value, same) or not torch.allclose(actual, representation_actor, atol=1e-6, rtol=1e-5):
            raise ValueError("no-cue interface or initialized actor copy differs")
        probabilities = torch.cat((actual, torch.zeros(1))).softmax(-1)
        expected_prob = torch.cat((expected, torch.zeros(1))).softmax(-1)
        controls = Calibration().map_distribution(probabilities.tolist())
        expected_controls = Calibration().map_distribution(expected_prob.tolist())
        from dataclasses import astuple
        state["rows"].append({"id": record["id"], "feature_max_error": feature_error,
            "actor_max_error": actor_error, "probability_max_error": float((probabilities - expected_prob).abs().max()),
            "control_max_error": max(abs(a-b) for a, b in zip(astuple(controls), astuple(expected_controls))),
            "no_cue_max_error": float((value-same).abs().max())})
        state["cursor"] += 1
        store.checkpoint(state, progress={"stage": "incumbent saved-output parity", "n": state["cursor"], "total": len(indices)})
        check()
    return {"passed": True, "tolerances": tol, "rows": state["rows"], "histories": len(indices),
            "feature_max_error": max(r["feature_max_error"] for r in state["rows"]),
            "actor_max_error": max(r["actor_max_error"] for r in state["rows"]),
            "source_receipts": assets["receipts"], "training_samples_added": 0}
