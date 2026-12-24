"""Read-only source reuse and a new, internally consistent initialization."""

import copy
import math
from pathlib import Path

from numerical_experiment.picar_head_rank.reuse import load_state, receipt
from numerical_experiment.picar_stm_shape.reuse import load_source
from .config import RAW_UNIT


def initialization_inputs(root):
    root = Path(root)
    original = load_source(root)
    path = root/"units"/RAW_UNIT
    seal = receipt(path)
    records = load_state(path)["records"]
    train = [r for r in records if not r["validation"]]
    valid = [r for r in records if r["validation"]]
    if len(train) != 3361 or len(valid) != 751:
        raise ValueError("the complete fourfold source split is required")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("initialization histories must be unique")
    if {r["episode_id"] for r in train} & {r["episode_id"] for r in valid}:
        raise ValueError("initialization train/validation episode leakage")
    if {r["id"] for r in train} != {r["id"] for r in original["train"]}:
        raise ValueError("cached teacher records differ from accepted training histories")
    return original, records, path, seal


def assemble_source(original, selected, prepared, fitted, archive, receipts):
    """Never combine old feature conditioning with the new Fisher/weights."""
    if len(prepared["train"]) != 3361 or len(prepared["validation"]) != 751:
        raise ValueError("incomplete refitted initialization")
    if archive["cursor"] != 3361:
        raise ValueError("initial Fisher does not include every training history")
    if archive["learner"]["retired"] != 0:
        raise ValueError("initial observations are not online retirements")
    return {**original, "parameters": selected["parameters"],
            "heads": fitted["selected_heads"], "learner": archive["learner"],
            "train": prepared["train"], "recipe": archive["learner"]["recipe"],
            "receipts": receipts,
            "provenance": {"original": copy.deepcopy(original["provenance"]),
                           "representation": "four_visual_frames_shared_current_context",
                           "uniform_initial_records": 3361, "initial_pi_used": False}}


def prior_charge(root):
    """Carry the previous stopped invocation once, not its individual probes."""
    import json

    path = Path(root)/"progress.json"
    row = json.loads(path.read_text())
    seconds = row["charged_seconds"]
    if row["status"] == "running" or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("prior attempt must be stopped with a valid final ledger")
    from numerical_experiment.picar.runtime import sha256_file
    return {"root": str(Path(root).resolve()), "charged_seconds": seconds,
            "progress_sha256": sha256_file(path)}
