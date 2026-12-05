"""Supplemental CPU resource unit with a populated rank-64 model Fisher."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_head_awac.model import Heads
from numerical_experiment.picar_head_awac.learner import Learner, Recipe
from numerical_experiment.picar_head_rank.numerics import _initial_factor
from numerical_experiment.picar_spatial_student import VERSION
from numerical_experiment.picar_spatial_student.config import OUTPUT, seed


def measure(recipe, hidden):
    learner = Learner(Heads(hidden=hidden, seed=seed("heads")), recipe, seed("full_rank_timing"), "td_fd")
    generator = torch.Generator().manual_seed(seed("full_rank_timing_covariates"))
    records = [{"id": f"timing:{i}", "feature": torch.randn(hidden, generator=generator),
        "next_feature": torch.randn(hidden, generator=generator), "action": torch.randn(7, generator=generator),
        "return": torch.tensor(.1), "reward": torch.tensor(.01), "discount": torch.tensor(.98),
        "arrival": i, "visits": 0} for i in range(65)]
    for i in range(12):
        learner.archive.update(_initial_factor(learner, records[i]), alpha=i/(i+1), beta=1/(i+1))
    if learner.archive.factor.shape[1] != 64:
        raise ValueError("resource archive did not reach 64 columns")
    baseline = copy.deepcopy(learner.state_dict())
    updates, admissions = [], []
    for _ in range(6):
        learner.load_state_dict(baseline)
        start = time.perf_counter()
        learner.fit(records, 150)
        updates.append(time.perf_counter()-start)
        start = time.perf_counter()
        learner.retire(records[-1])
        admissions.append(time.perf_counter()-start)
    learner.load_state_dict(baseline)
    return {"hidden_size": hidden, "rank": 64, "realized_rank": learner.archive.factor.shape[1],
            "ltm": len(learner.ltm), "stm": len(learner.stm), "batch_size": 65,
            "update_seconds": statistics.median(updates[1:]),
            "fisher_seconds": statistics.median(admissions[1:]), "repeats": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    parent = json.loads((args.root/"orchestration/config.json").read_text())
    config = {"schema_version": 1, "version": VERSION, "operation": "resource",
              "settings": {"supplement": "populated_rank64"}, "producer_sha256": sha256_file(Path(__file__)),
              "recipe": parent["recipe"], "seed": seed("full_rank_timing"),
              "observations_acquired": 0, "discarded_timing_updates": True}
    suffix = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    path = args.root/"units"/("resource-rank64-"+suffix)
    with RunStore(path, config, resume=True, checkpoint_policy="journal-v1") as store:
        if not store.completed:
            start = time.monotonic()
            rows = [measure(Recipe(**parent["recipe"]), h) for h in (64, 128)]
            store._write_root("profile.py", Path(__file__).read_bytes())
            store.checkpoint({"rows": rows})
            store.complete({"schema_version": 1, "version": VERSION, "operation": "resource",
                "settings": config["settings"], "unit_path": str(path.resolve()), "rows": [],
                "head_profiles": rows, "selected_resolution": [320, 240], "model_load_seconds": 0.,
                "selection_reason": "Supplement: populated rank-64 CPU archive; model-derived synthetic covariates; no training data or accepted updates added.",
                "active_seconds": time.monotonic()-start, "observations_acquired": 0})
    print((path/"summary.json").read_text())


if __name__ == "__main__":
    main()
