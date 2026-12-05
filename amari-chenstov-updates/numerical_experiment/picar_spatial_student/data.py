"""New stationary observations only, with immutable episode splits and features."""

import copy
import hashlib
import io
from pathlib import Path

import torch

from numerical_experiment.picar.models import batch_digest
from numerical_experiment.picar_head_awac.data import unpack_history
from numerical_experiment.picar_coaching.initialization import representation_parameters
from .config import seed


def load_state(path):
    """Spatial summaries are larger than the old 128 MiB scalar-feature cap."""
    from numerical_experiment.picar_head_rank.reuse import receipt, verify_file
    path = Path(path)
    seal = receipt(path)
    if seal["state"]["bytes"] > 768*1024*1024:
        raise ValueError("Fix 9 checkpoint exceeds the 768 MiB read bound")
    state = path/"transactions"/seal["commit_id"]/"state.pt"
    verify_file(state, seal["state"])
    return torch.load(io.BytesIO(state.read_bytes()), map_location="cpu", weights_only=True)


def split_records(records):
    result = []
    for source in records:
        item = copy.deepcopy(source)
        ep = "fix9/" + item["episode_id"]
        value = hashlib.sha256(f"{seed('split')}:{ep}".encode()).digest()
        item.update(id="fix9/"+item["id"], episode_id=ep, origin="new",
                    validation=int.from_bytes(value[:8], "big") % 5 == 0)
        result.append(item)
    from numerical_experiment.picar_initialization_repair.sources import validate_union
    validate_union(result)
    return result


def semantic_features(model, records, frames, store, check):
    state = store.load_checkpoint(trusted=True) or {"cursor": 0, "records": []}
    for record in records[state["cursor"]:]:
        history, nxt = (unpack_history(record[key], frames) for key in ("history", "next_history"))
        with torch.no_grad():
            semantic = model.encoder.inference_features(history, role="learner")[0].cpu()
            next_semantic = model.encoder.inference_features(nxt, role="learner")[0].cpu()
        result = {k: copy.deepcopy(v) for k, v in record.items()
                  if k not in {"history", "next_history", "feature", "next_feature"}}
        result.update(semantic=semantic, next_semantic=next_semantic,
            controls=history["executed_actions"].cpu(), elapsed=history["elapsed"].cpu(),
            next_controls=nxt["executed_actions"].cpu(), next_elapsed=nxt["elapsed"].cpu(),
            history_digest=batch_digest(history),
            guided=bool(history.get("coaching_instruction_ids", [[]])[0]))
        state["records"].append(result)
        state["cursor"] += 1
        if state["cursor"] % 8 == 0 or state["cursor"] == len(records):
            store.checkpoint(state, progress={"stage": "spatial frozen features", "n": state["cursor"], "total": len(records)})
            check()
    return {"unique_histories": len(records), "train_count": sum(not r["validation"] for r in records),
            "validation_count": sum(r["validation"] for r in records), "frozen_encoder": True,
            "cached_next_histories": True}


def head_features(model, records, store, check):
    state = store.load_checkpoint(trusted=True) or {"cursor": 0, "train": [], "validation": []}
    for record in records[state["cursor"]:]:
        with torch.no_grad():
            _, (h, _) = model._run({"executed_actions": record["controls"], "elapsed": record["elapsed"]}, record["semantic"])
            _, (nxt, _) = model._run({"executed_actions": record["next_controls"], "elapsed": record["next_elapsed"]}, record["next_semantic"])
        value = {k: copy.deepcopy(record[k]) for k in ("id", "episode_id", "action", "reward", "discount", "return", "arrival", "visits")}
        value.update(feature=h[0].cpu(), next_feature=nxt[0].cpu())
        state["validation" if record["validation"] else "train"].append(value)
        state["cursor"] += 1
        if state["cursor"] % 32 == 0 or state["cursor"] == len(records):
            state["source_parameters"] = representation_parameters(model)
            store.checkpoint(state, progress={"stage": "accepted recurrent features", "n": state["cursor"], "total": len(records)})
            check()
    return {"train_count": len(state["train"]), "validation_count": len(state["validation"]), "initial_pi_used": False}


def collection_timings(state):
    """Measure receipt latency from saved acquisition rows, not inference alone."""
    import numpy as np
    rows = []
    for episode in state["episodes"]:
        path = episode.get("episode_artifact")
        if path:
            episode = torch.load(path, map_location="cpu", weights_only=True)
            rows.extend(episode.get("rows", []))
    latency = [r["receipt"]["received_at_s"]-r["generated_at"] for r in rows
               if r.get("generated_at") is not None and r.get("receipt")]
    return {"camera_to_command_median_s": float(np.median(latency)) if latency else None,
            "camera_to_command_p95_s": float(np.quantile(latency, .95)) if latency else None,
            "physical_intervals": len(rows), "policy_commands": len(latency),
            "fallback_actions": sum(bool(r.get("fallback")) for r in rows),
            "fallback_fraction": sum(bool(r.get("fallback")) for r in rows)/max(1, len(rows))}
