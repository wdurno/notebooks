"""Restore the exact pre-online pipeline and original, fixed episode splits."""

import copy
import json
from pathlib import Path

import torch

from numerical_experiment.picar.models import batch_digest
from numerical_experiment.picar.storage import FrameStore
from numerical_experiment.picar_head_rank.reuse import load_state, one, receipt
from numerical_experiment.picar_head_awac.data import append_history, pack_history, source_data
from .config import PROJECT, selected_recipe


def resolve(source, rank_source):
    paths = {}
    receipts = {}
    for prefix, root, operations in (("source", source, ("features", "initial_fit", "selection")),
                                     ("rank", rank_source, ("initial_archives", "selection"))):
        root = Path(root)
        receipts[prefix] = receipt(root / "orchestration")
        for operation in operations:
            matches = list((root / "units").glob(operation + "-*/summary.json"))
            if len(matches) != 1:
                raise ValueError(f"ambiguous incumbent asset {prefix}:{operation}")
            path = matches[0].parent
            paths[prefix + "_" + operation] = str(path)
            receipts[prefix + "_" + operation] = receipt(path)
    cfg = json.loads((Path(source) / "orchestration/config.json").read_text())
    demonstration_source = Path(cfg["source"])
    receipts["demonstrations"] = receipt(demonstration_source / "orchestration")
    from numerical_experiment.picar.runtime import sha256_file
    for name, value in cfg["sources"].items():
        if sha256_file(PROJECT / name) != value:
            raise ValueError("frozen incumbent source changed: " + name)
    prepared = load_state(paths["source_features"])
    fitted = load_state(paths["source_initial_fit"])
    archives = load_state(paths["rank_initial_archives"])["archives"]
    archive = archives.get(64, archives.get("64"))
    if archive is None:
        raise ValueError("incumbent rank-64 initialization is absent")
    return {"paths": paths, "receipts": receipts, "prepared": prepared,
            "heads": fitted["selected_heads"], "archive": archive,
            "parameters": prepared["source_parameters"], "recipe": selected_recipe(source),
            "model_path": cfg.get("model_path"), "demonstration_source": str(demonstration_source)}


def original_records(source, assets, store, check):
    """Pack original pixels once; retain targets and train/validation membership."""
    saved = store.load_checkpoint(trusted=True) or {"records": [], "cursor": 0}
    if saved.get("done"):
        return saved
    data, labeled = source_data(assets["demonstration_source"])
    episodes = {item["episode"]["episode_id"]: item for item in data["episodes"]}
    expected = {r["id"]: r for split in ("train", "validation") for r in assets["prepared"][split]}
    ordered = [(split, r) for split in ("train", "validation") for r in labeled[split]]
    for split, record in ordered[saved["cursor"]:]:
        history = record["history"]
        key = record["record_id"]
        if key not in expected or batch_digest(history) != expected[key]["history_digest"]:
            raise ValueError("original history identity differs from sealed feature")
        item = episodes[record["episode_id"]]
        row = next(r for r in item["episode"]["intervals"] if r["arrival"] == record["source_arrival"])
        rgb = FrameStore(item["frames_root"], readonly=True).get(row["frame_ref"])
        nxt = append_history(history, {"rgb": rgb,
            "time": float(history["decision_time"][0, -1]) + row["elapsed_s"],
            "elapsed": row["elapsed_s"],
            "action": tuple(row["controls"].values()) if isinstance(row["controls"], dict) else row["controls"]})
        saved["records"].append({**copy.deepcopy(expected[key]),
            "history": pack_history(history, store.frames), "next_history": pack_history(nxt, store.frames),
            "teacher_probabilities": record["executed_probabilities"].cpu(),
            "validation": split == "validation", "origin": "original"})
        saved["cursor"] += 1
        if saved["cursor"] % 16 == 0 or saved["cursor"] == len(ordered):
            store.checkpoint(saved, progress={"stage": "original causal dataset", "n": saved["cursor"], "total": len(ordered)})
            check()
    if len(saved["records"]) != 580:
        raise ValueError("expected the exact original 580 histories")
    saved["done"] = True
    store.checkpoint(saved)
    return saved


def validate_union(records):
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate unique history")
    train = {r["episode_id"] for r in records if not r["validation"]}
    valid = {r["episode_id"] for r in records if r["validation"]}
    if not train or not valid or train & valid:
        raise ValueError("episode train/validation split is invalid")
    return {"unique_histories": len(ids), "train_count": sum(not r["validation"] for r in records),
            "validation_count": sum(r["validation"] for r in records), "episode_split_disjoint": True}
