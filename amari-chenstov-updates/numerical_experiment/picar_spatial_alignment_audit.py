"""Recover signed steering errors from sealed Fix 9 fits, without new training."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_head_rank.reuse import receipt
from numerical_experiment.picar_coaching.initialization import restore_representation
from numerical_experiment.picar_spatial_student import VERSION
from numerical_experiment.picar_spatial_student.data import load_state
from numerical_experiment.picar_spatial_student.model import SpatialStudent
from numerical_experiment.picar_spatial_student.numerics import grouped, predictions
from src.robotics.actions import Calibration


def steering_errors(model, records):
    """Signed error is student minus teacher probability-weighted steering."""
    calibration = Calibration()
    steering = torch.tensor([calibration.map_distribution(
        [float(i == j) for i in range(8)]).steering_rad for j in range(8)])
    values = {(split, direction): [] for split in (False, True) for direction in range(3)}
    with torch.no_grad():
        for rows in grouped(records):
            logp = predictions(model, rows)
            q = torch.stack([r["teacher_probabilities"].reshape(8) for r in rows]).to(logp)
            errors = ((logp.exp() - q) @ steering.to(logp)).tolist()
            for record, direction, error in zip(rows, q.argmax(-1).tolist(), errors):
                if direction < 3:
                    values[bool(record["validation"]), direction].append(error)
    directions = ("left", "right", "straight")
    return [{"split": "validation" if split else "train", "group": directions[direction],
             "count": len(errors), "steering_error_mean": sum(errors)/len(errors)}
            for (split, direction), errors in values.items() if errors]


def run(root):
    root = Path(root).resolve()
    paths = []
    for path in sorted((root/"units").iterdir()):
        if (path/"COMPLETED").is_file():
            summary = json.loads((path/"summary.json").read_text())
            if summary.get("operation") in ("semantic_features", "distillation"):
                paths.append((path, summary))
    features = [(p, s) for p, s in paths if s["operation"] == "semantic_features"]
    fits = [(p, s) for p, s in paths if s["operation"] == "distillation"]
    if len(features) != 1 or {s["hidden_size"] for _, s in fits} != {64, 128} or len(fits) != 2:
        raise ValueError("both sealed matched fits and one feature unit are required")
    producer = Path(__file__).resolve()
    identity = {"schema_version": 1, "version": VERSION, "operation": "alignment_audit",
        "settings": {"kind": "signed_steering_error"},
        "inputs": [receipt(path) for path, _ in paths],
        "producer_sha256": hashlib.sha256(producer.read_bytes()).hexdigest()}
    suffix = hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:12]
    output = root/"reporting/alignment"/suffix
    with RunStore(output, identity, resume=True, checkpoint_policy="journal-v1") as store:
        if store.completed:
            return json.loads((output/"summary.json").read_text())
        records = load_state(features[0][0])["records"]
        class CachedEncoder(nn.Module):
            hidden_size = records[0]["semantic"].shape[-1]
            context_length = 4
        rows = []
        for path, summary in fits:
            model = SpatialStudent(CachedEncoder(), summary["hidden_size"])
            state = load_state(path)
            for criterion, candidate in state["best"].items():
                restore_representation(model, candidate["parameters"])
                rows.extend({**row, "hidden_size": summary["hidden_size"],
                    "criterion": criterion, "epoch": candidate["epoch"]}
                    for row in steering_errors(model, records))
        store._write_root("producer.py", producer.read_bytes())
        result = {**identity, "unit_path": str(output), "rows": rows,
                  "new_acquisitions": 0, "training_updates": 0,
                  "note": "Post-fit bias diagnostic only; no selection or numerical settings changed"}
        store.checkpoint({"rows": rows})
        store.complete(result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(args.root)
    print(canonical_json({"unit": result["unit_path"], "groups": len(result["rows"]),
                          "new_acquisitions": result["new_acquisitions"]}))


if __name__ == "__main__":
    main()
