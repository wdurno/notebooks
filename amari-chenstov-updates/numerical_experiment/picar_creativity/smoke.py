"""Live CUDA smoke with bounded simulator paths and no campaign data."""

import argparse
import json
import os
from pathlib import Path

import torch

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_head_awac.model import FrozenFeatures
from numerical_experiment.picar_stm_shape.model import create_learner

from .acquisition import Acquisition, calibrate, make_bank
from .branch import load_case, rollout
from .config import CONDITIONS, ROOT, SOURCE, seed
from .reuse import load_initial, load_runtime
from .trajectory import CreativityTrajectory


def run(root, *, offline, model_path=None):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(2)
    source = load_initial(SOURCE)
    model, scorer = load_runtime(source, root, model_path=model_path, offline=offline)
    recipe = Recipe(**source["recipe"])
    records = [dict(r, id=r["id"]) for r in source["train"][:48]]
    learner = create_learner(source, "H1", recipe, seed("smoke"))
    bank = make_bank(learner, records[:12], seed("smoke:bank"))
    calibration = calibrate(learner, bank, records[12:], seed("smoke:calibration"),
                            populated=records[:24])
    print(json.dumps({"smoke_calibration": calibration}), flush=True)
    for arm in CONDITIONS:
        state = {"version": "plan22-live-smoke-v1", "condition": arm, "intervals": 4}
        with RunStore(root / arm, state) as store:
            features = FrozenFeatures(model, "plan22-smoke")
            r = CreativityTrajectory(create_learner(source, "H1", recipe, seed("smoke")), features,
                scorer, store, lambda: None, model=model, label=arm, phase="smoke", seed=seed("smoke"),
                total=4, checkpoints=(0, 4), acquisition=Acquisition(seed("smoke"), bank, calibration),
                enforce_readiness=False)
            ep = r.episode(seed("smoke:layout"))
            labels = r.label()
            if not labels:
                raise RuntimeError("smoke did not collect any real policy actions")
            result = r.learner.fit(labels, r.s["n"])
            r.finish_episode()
            r.save()
            summary = {"condition": arm, "intervals": ep["interval_count"],
                       "accepted": ep["accepted_decisions"], "end": ep["end_reason"],
                       "nll": result["data_nll"], "delivery": ep["delivery_health"]}
            if arm == "R":
                i = next(i for i, row in enumerate(ep["rows"][:-1]) if row.get("next_history"))
                snapshot, history = load_case(ep["episode_artifact"], i)
                a = labels[0]["action"]
                branch = rollout(snapshot, history, a, r.learner, features, scorer,
                                 lambda: None, case="smoke")
                summary["development_branch_return"] = branch["observed_return"]
            store.complete(summary)
            print(json.dumps({"condition": arm, "accepted": summary["accepted"], "end": summary["end"],
                              "nll": summary["nll"],
                              "p95": ep["delivery_health"]["service_p95_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT.parent / "smoke-v1")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    run(args.root, offline=args.offline, model_path=args.model_path)
