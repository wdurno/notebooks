"""Verified collection reuse, episode subsets and content-addressed frozen rows."""

from collections import Counter, OrderedDict
import copy
import hashlib
import io
import json
from pathlib import Path

import torch

from numerical_experiment.picar.storage import FrameStore, _atomic_bytes
from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_head_awac.data import unpack_history
from numerical_experiment.picar_spatial_student.data import load_state, split_records as old_split
from .config import seed, TRAIN_MINIMUM
from .model import prefix


def split_new(records):
    result = []
    for source in records:
        item = copy.deepcopy(source)
        ep = "fix10/" + item["episode_id"]
        value = hashlib.sha256(f"{seed('split')}:{ep}".encode()).digest()
        item.update(id="fix10/"+item["id"], episode_id=ep, origin="new",
                    validation=int.from_bytes(value[:8], "big") % 5 == 0)
        result.append(item)
    return result


def nested(records, scale):
    if scale not in (1, 2, 4):
        raise ValueError("only 1x/2x/4x subsets are defined")
    valid = [r for r in records if r["validation"]]
    train = [r for r in records if not r["validation"]]
    original = [r for r in train if r["id"].startswith("fix9/")]
    if len(original) != 807:
        raise ValueError("compatible original training set must contain 807 histories")
    chosen = list(original)
    if scale > 1:
        episodes = {}
        for record in train:
            if not record["id"].startswith("fix9/"):
                episodes.setdefault(record["episode_id"], []).append(record)
        for rows in episodes.values():
            chosen.extend(rows)
            if scale == 2 and len(chosen) >= 1614:
                break
    if scale == 4 and len(chosen) < TRAIN_MINIMUM:
        raise ValueError("fourfold training count not reached")
    if {r["episode_id"] for r in chosen} & {r["episode_id"] for r in valid}:
        raise ValueError("train/validation episode leakage")
    return chosen + valid


class JoinedFrames:
    def __init__(self, roots):
        self.stores = [FrameStore(Path(root)/"frames", readonly=True) for root in roots]

    def get(self, reference):
        for store in self.stores:
            if store._path(reference).exists():
                return store.get(reference)
        raise FileNotFoundError("missing immutable frame: " + reference)


class TensorRows:
    def __init__(self, root, *, writable=False, capacity=4096):
        self.root, self.writable = Path(root), writable
        self.capacity, self.cache = capacity, OrderedDict()
        if writable:
            self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key, value):
        if not self.writable:
            raise ValueError("frozen tensor store is read-only")
        path = self.root/(key+".pt")
        if not path.exists():
            buffer = io.BytesIO()
            torch.save(value.detach().cpu().contiguous(), buffer)
            _atomic_bytes(path, buffer.getvalue())
        return {"key": key, "sha256": sha256_file(path), "bytes": path.stat().st_size}

    def get(self, reference):
        key = reference["key"]
        if key not in self.cache:
            if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                raise ValueError("invalid frozen tensor reference")
            path = self.root/(key+".pt")
            if path.stat().st_size != reference["bytes"] or sha256_file(path) != reference["sha256"]:
                raise ValueError("frozen tensor checksum mismatch")
            value = torch.load(path, weights_only=True, map_location="cpu")
            if not torch.isfinite(value).all():
                raise ValueError("nonfinite frozen features")
            self.cache[key] = value
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def semantic(self, record, *, next_history=False):
        rows = record["next_rows" if next_history else "rows"]
        values = [torch.cat((self.get(r["visual"]), self.get(r["context"])[None]), 0) for r in rows]
        return torch.stack(values)[None]

    def history(self, record, *, next_history=False):
        return {"executed_actions": record["next_controls" if next_history else "controls"],
                "elapsed": record["next_elapsed" if next_history else "elapsed"],
                "visual_grid": record["grid"]}


def prepare_features(encoder, records, frames, store, check):
    state = store.load_checkpoint(trusted=True) or {"cursor": 0, "records": []}
    tensors = TensorRows(store.root/"tensors", writable=True, capacity=32)
    for record in records[state["cursor"]:]:
        result = {k: copy.deepcopy(record[k]) for k in (
            "id", "episode_id", "validation", "origin", "action", "reward", "discount", "return", "arrival", "visits", "teacher_probabilities")}
        for next_history, key in ((False, "history"), (True, "next_history")):
            history = unpack_history(record[key], frames)
            rows = []
            for j in range(history["images"].shape[1]):
                row = encoder.row(prefix(history, j))
                rows.append({"visual": tensors.put(row["image_hash"], row["visual"]),
                             "context": tensors.put(row["input_hash"], row["context"])})
            result["next_rows" if next_history else "rows"] = rows
            result["grid"] = row["grid"]
            result["next_controls" if next_history else "controls"] = history["executed_actions"].cpu()
            result["next_elapsed" if next_history else "elapsed"] = history["elapsed"].cpu()
            if not next_history:
                from numerical_experiment.picar.models import render_context
                from numerical_experiment.picar_initialization_repair.execution import teacher_context
                context = json.loads(render_context(teacher_context(history), 0, history["images"].shape[1]-1))
                result["guided"] = any(e["status"] == "active" for e in context["instructions"])
        state["records"].append(result)
        state["cursor"] += 1
        if state["cursor"] % 8 == 0 or state["cursor"] == len(records):
            store.checkpoint(state, progress={"stage": "frozen visual and matched-language features",
                "n": state["cursor"], "total": len(records)})
            check()
    return {"unique_histories": len(records), "train_count": sum(not r["validation"] for r in records),
            "validation_count": sum(r["validation"] for r in records),
            "episodes": len({r["episode_id"] for r in records}),
            "action_counts": dict(Counter(int(r["teacher_probabilities"].argmax()) for r in records)),
            "tensor_files": len(list(tensors.root.glob("*.pt"))), "all_frozen": True,
            "tensors_bytes": sum(p.stat().st_size for p in tensors.root.glob("*.pt"))}


def head_features(model, records, tensors, store, check):
    from numerical_experiment.picar_coaching.initialization import representation_parameters
    state = store.load_checkpoint(trusted=True) or {"cursor": 0, "train": [], "validation": []}
    for record in records[state["cursor"]:]:
        with torch.no_grad():
            _, (h, _) = model._run(tensors.history(record), tensors.semantic(record))
            _, (n, _) = model._run(tensors.history(record, next_history=True), tensors.semantic(record, next_history=True))
        value = {k: copy.deepcopy(record[k]) for k in ("id", "episode_id", "action", "reward", "discount", "return", "arrival", "visits")}
        value.update(feature=h[0].cpu(), next_feature=n[0].cpu())
        state["validation" if record["validation"] else "train"].append(value)
        state["cursor"] += 1
        if state["cursor"] % 32 == 0 or state["cursor"] == len(records):
            state["source_parameters"] = representation_parameters(model)
            store.checkpoint(state, progress={"stage": "accepted recurrent features", "n": state["cursor"], "total": len(records)})
            check()
    return {"train_count": len(state["train"]), "validation_count": len(state["validation"])}
