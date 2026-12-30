"""Run only the bounded Plan 24 teaching pilot after sealed incumbent readiness."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path
import time
import traceback

import torch

from . import (campaign, generic, incumbent_confirmation, long_fit, readiness, repair, repair_sim,
               storage, teacher, teaching, teaching_pilot, timing_campaign, timing_runtime)


ROOT = teaching_pilot.ROOT.with_name("foundation-teaching-pilot-v2")
SOURCE = incumbent_confirmation.ROOT
TRAIN_STARTS = 3
TEST_STARTS = 6


def qualified_model(source):
    ready = storage.sealed(source, "incumbent-ready", verify=True)
    archive = storage.sealed(source, "incumbent-initialized", verify=True)
    critic = storage.sealed(source, "fresh-critic-gate", verify=True)
    if ready is None or archive is None or critic is None:
        raise campaign.Held("Phase 2 requires all three sealed incumbent readiness checks")
    if (not critic["passed"] or archive["probe_penalty"] <= 0 or archive["fisher_trace"] <= 0
            or archive["retired"] != 0 or not readiness.passed(ready["results"])):
        raise campaign.Held("Phase 2 incumbent readiness checks did not pass")
    model = Path(ready["model"])
    if storage.digest(model) != ready["model_sha256"]:
        raise RuntimeError("The qualified visual policy changed")
    return model


def verify(c):
    model = qualified_model(SOURCE)
    modules = (generic, readiness, repair, repair_sim, teacher, teaching, teaching_pilot,
               timing_campaign, timing_runtime)
    files = [Path(__file__), *(Path(module.__file__) for module in modules)]
    contract = dict(schema=1, parent=str(campaign.ROOT), incumbent_confirmation=str(SOURCE),
                    receipts={key: storage.digest(SOURCE / "units" / key / "COMPLETED")
                              for key in ("incumbent-ready", "incumbent-initialized", "fresh-critic-gate")},
                    model_sha256=storage.digest(model), starts=[TRAIN_STARTS, TEST_STARTS],
                    mode="frozen-action primitives; persistent settings only", phase3=False,
                    code={f.name: storage.digest(f) for f in files})
    path = c.root / "repair-contract.json"
    if path.exists() and storage.read(path) != contract:
        raise RuntimeError("Phase 2 prerequisites or teaching code changed; use a new run")
    if not path.exists():
        storage.write(path, contract)
    with (SOURCE / "events.jsonl").open() as file:
        for row in map(json.loads, file):
            if row["type"] == "readiness_point":
                c.events.emit(row["id"], row["type"], row["phase"],
                              **{k: v for k, v in row.items() if k not in ("id", "type", "phase", "time")})
    return model


def panels(c, role, size, *, qualification):
    ball = timing_campaign.bank(c, f"phase2-ball-{role}", size, qualification=qualification)
    dock = timing_campaign.bank(c, f"phase2-dock-{role}", size, qualification=qualification)
    return {"stop": [scene for scene in ball if scene.task == "stop"],
            "passage": [scene for scene in ball if scene.task == "passage"],
            "dock": [scene for scene in dock if scene.task == "stop"]}


def execute(c):
    c.operation_is("2", "Verify the sealed Phase 2 prerequisites", 1)
    model = repair.load_model(verify(c), c.device)
    training = panels(c, "training", TRAIN_STARTS, qualification=False)
    test = panels(c, "test", TEST_STARTS, qualification=True)
    if ({scene.seed for bank in training.values() for scene in bank}
            & {scene.seed for bank in test.values() for scene in bank}):
        raise RuntimeError("Phase 2 training and evaluation starts overlap")
    owners = list(product(*teaching.OPTIONS.values()))
    c.operation_is("2", "Matched implicit-teaching and docking pilot", len(owners), rate_unit="owners")
    blocks = []
    for i, choices in enumerate(owners):
        c.guard()
        key = f"teaching-owner-{i:02d}"
        fresh = not (c.root / "units" / key).exists()
        blocks.append(teaching_pilot.owner_block(c, model, i,
                      dict(zip(teaching.OPTIONS, choices, strict=True)), training, test))
        c.done = i + 1
        c.fresh_work += int(fresh)
        c.status(force=True)
    summary = teaching_pilot.summarize(blocks)
    key = "teaching-pilot"
    prior = storage.sealed(c.root, key, verify=True)
    if prior is None:
        with storage.unit(c.root, key) as pending:
            storage.write(pending / "summary.json", summary)
    elif summary != prior:
        raise RuntimeError("Teaching summary differs from sealed owner histories")
    c.events.emit(key, "teaching_point", "2", **summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["success_gate"]:
        raise campaign.Held("Phase 2 finished but missed a development target. Phase 3 not launched.")
    return "Bounded Phase 2 teaching and docking pilot passed. Phase 3 not launched."


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "status", "stop", "report"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--clear-stop", action="store_true")
    args = cli.parse_args()
    root = args.root.resolve()
    if args.action == "status":
        print(json.dumps(storage.read(root / "status.json"), indent=2))
        return
    if args.action == "report":
        from .report import publish
        print(publish(root, long_fit.NOTE))
        return
    if args.action == "stop":
        if not (root / "config.json").exists():
            cli.error("No Phase 2 pilot to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    if any(root == prior or prior in root.parents for prior in
           (SOURCE, teaching_pilot.ROOT, readiness.ROOT, timing_campaign.ROOT, campaign.ROOT)):
        cli.error("Use a separate Phase 2 artifact root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    source = storage.read(SOURCE / "status.json")
    if source["state"] != "completed":
        cli.error("The prerequisite incumbent confirmation did not finish")
    preceding = source["elapsed_hours"]
    with storage.locked(root):
        finished = storage.sealed(root, "teaching-pilot", verify=True)
        started = (root / "status.json").exists()
        if finished is not None and started and storage.read(root / "status.json")["state"] in ("completed", "held"):
            cli.error("The pilot is already sealed; use report to inspect the results")
        c = campaign.Campaign(root, long_fit.NOTE, replace(campaign.Recipe(), stage_hours=preceding + 1.),
                              torch.device("cuda"), args.resume)
        if not started:
            c.past_hours = preceding
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        try:
            message = execute(c)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except Exception as error:
            kind = "held" if isinstance(error, campaign.Held) else "error"
            if kind == "error":
                traceback.print_exc()
            c.events.emit(f"{kind}:{time.time_ns()}", "warning", "2", severity="hold" if kind == "held" else "error",
                          message=str(error), needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if kind == "error":
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
