"""Compare critic targets on the immutable Plan 24 incumbent transitions."""

from argparse import ArgumentParser
from dataclasses import replace
import os
from pathlib import Path
import time

import torch

from numerical_experiment.picar_head_awac.learner import batch
from src.seeding import derive_component_seed

from . import campaign, incumbent, storage, teaching_pilot


METHODS = ("sampled_td", "zero_residual_td", "observed_return")


@torch.no_grad()
def zero_residual_target(learner, data):
    """Keep the twin minimum, but bootstrap under the policy that made the data."""
    next_q = learner.coordinates.predict(learner.target, data["next_feature"],
                                         torch.zeros_like(data["action"]))
    return data["reward"] + data["discount"] * torch.minimum(next_q["q1"], next_q["q2"])


class ZeroResidualLearner(incumbent.Learner):
    def design(self, records, *, generator="targets"):
        data, design, diagnostics = super().design(records, generator=generator)
        return data, replace(design, targets=zero_residual_target(self, data)), diagnostics


def read_rows(source, split, count):
    rows, receipts = [], []
    open_ends = 0
    for directory in sorted((source / "units").glob(f"init-data-{split}-*")):
        receipt = storage.sealed(source, directory.name, verify=True)
        data = torch.load(directory / "records.pt", map_location="cpu", weights_only=True)
        if len(data) != receipt["n"] or any(torch.count_nonzero(r["action"]) for r in data):
            raise ValueError(f"Not the frozen zero-residual rollout: {directory.name}")
        if data and data[-1]["discount"] > 0:
            open_ends += 1
        rows.extend(data)
        receipts.append((directory.name, storage.digest(directory / "COMPLETED")))
        if len(rows) >= count:
            return rows[:count], receipts, open_ends
    raise ValueError(f"Missing sealed {split} transitions")


@torch.no_grad()
def evaluate(learner, data):
    q = learner.coordinates.predict(learner.vector, data["feature"], data["action"])
    prediction = q["q1"].lerp(q["q2"], .5)
    residual = prediction - data["return"]
    return dict(return_mse=float(residual.square().mean()), mean_error=float(residual.mean()),
                mean_prediction=float(prediction.mean()))


def run(source, root, device):
    tick = time.monotonic()
    config = storage.read(source / "config.json")
    failed = storage.sealed(source, "initialized-critics", verify=True)
    if failed is None or failed["after_mse"] <= 1.20 * failed["before_mse"]:
        raise ValueError("This audit expects the stopped Plan 24 critic fit")
    train, train_receipts, train_open = read_rows(source, "train", failed["train"])
    valid, valid_receipts, valid_open = read_rows(source, "validation", failed["validation"])
    source_seed = config["contract"]["recipe"]["seed"]
    component_seed = lambda name: derive_component_seed(source_seed, f"plan24:{name}")
    init_seed = component_seed("incumbent:init")
    valid_batch = batch(valid, device)
    train_batch = batch(train, device)
    results = {}
    for method in METHODS:
        learner = incumbent.create(init_seed, device)
        if method == "zero_residual_td":
            learner = ZeroResidualLearner(learner.heads, learner.recipe, init_seed, learner.method)
        elif method == "observed_return":
            learner.method = "mc_replay"
        curve = []

        def score(step, _opt_state=None, loss=None):
            curve.append(dict(update=step, training_objective=loss,
                              train=evaluate(learner, train_batch), validation=evaluate(learner, valid_batch)))

        score(0)
        incumbent.fit_critics(learner, train, 1600, lambda step: component_seed(f"incumbent:critic:{step}"),
                              save=score)
        start, end = curve[0]["validation"], curve[-1]["validation"]
        results[method] = dict(curve=curve, gate_pass=end["return_mse"] <= 1.20 * start["return_mse"])
        print(f"{method}: held-out return MSE {start['return_mse']:.6g} -> {end['return_mse']:.6g}", flush=True)
    control = results["sampled_td"]["curve"]
    reproduction_error = abs(control[-1]["validation"]["return_mse"] - failed["after_mse"])
    with storage.unit(root, "critic-support-audit") as pending:
        storage.write(pending / "summary.json", dict(
            schema=1, source=str(source), source_config=storage.digest(source / "config.json"),
            input_receipts=train_receipts + valid_receipts, device=str(device), torch=str(torch.__version__),
            git=campaign.git("rev-parse", "HEAD"), dirty=bool(campaign.git("status", "--porcelain")),
            audit_code=storage.digest(Path(__file__)), incumbent_code=storage.digest(Path(incumbent.__file__)),
            seed=source_seed, updates=1600, elapsed_s=time.monotonic()-tick,
            sampled_control_reproduction_error=reproduction_error, stopped_run=failed,
            train_open_ends=train_open, validation_open_ends=valid_open,
            validation_return_mean=float(valid_batch["return"].mean()), results=results))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=teaching_pilot.ROOT)
    cli.add_argument("--root", type=Path, default=teaching_pilot.ROOT.with_name("critic-support-audit-v1"))
    cli.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = cli.parse_args()
    source, root = args.source.resolve(), args.root.resolve()
    if source == root or source in root.parents:
        cli.error("Write audit results to a separate run root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    with storage.locked(root):
        if storage.sealed(root, "critic-support-audit", verify=True) is not None:
            cli.error("The audit already completed; use a new root for a new run")
        run(source, root, torch.device(args.device))


if __name__ == "__main__":
    main()
