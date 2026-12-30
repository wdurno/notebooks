"""Bounded Phase 2 pilot and incumbent gate; never launches Phase 3."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import campaign, incumbent_init, long_fit, readiness, repair, storage, teaching, timing_campaign


ROOT = readiness.ROOT.with_name("foundation-teaching-pilot-v1")


def verify(c, smoke):
    prior = readiness.ROOT
    if not smoke and storage.sealed(prior, "generic-qualified", verify=True) is None:
        raise campaign.Held("The prerequisite generic-cue gate did not pass")
    files = ("teaching_pilot.py", "teaching.py", "incumbent.py", "incumbent_init.py",
             "generic.py", "readiness.py", "timing_campaign.py", "timing_runtime.py")
    source = timing_campaign.ROOT
    receipt = storage.digest(source / "units/timing-qualified/COMPLETED")
    captured = {"schema": 1, "parent": str(campaign.ROOT), "timing_receipt": receipt,
                "generic_receipt": (None if smoke else storage.digest(prior / "units/generic-qualified/COMPLETED")),
                "code": {n: storage.digest(Path(__file__).with_name(n)) for n in files},
                "method": "frozen skill policy, small persistent preferences from executed takeovers",
                "smoke": smoke, "interference": "new dock assignment, separate visibly marked context"}
    file = c.root / "repair-contract.json"
    if file.exists() and storage.read(file) != captured:
        raise RuntimeError("Teaching pilot inputs or settings changed")
    if not file.exists():
        storage.write(file, captured)


def owner_block(c, model, index, owner, training, test):
    key = f"teaching-owner-{index:02d}"
    prior = storage.sealed(c.root, key, verify=True)
    if prior is not None:
        return prior
    memory = teaching.Preferences()
    neutral = teaching.Preferences()
    records = []
    attention = dict(personalization=0., interference=0.)

    def episode(stage, label, task, j, state, *, coaching=False):
        c.guard()
        # Matched exogenous starting scenes across opposing owners, and paired
        # pre/post endpoints. Neither the scene seed nor cue encodes the owner.
        scene = (training if coaching else test)[task][j]
        rng = np.random.default_rng(c.seed(f"p2:rollout:{scene.seed}"))
        if coaching:
            clock = "interference" if task == "dock" else "personalization"
            ceiling = 120 if task == "dock" else 480
            if attention[clock] + 30 > ceiling:
                raise RuntimeError("Attempted to exceed the simulated attention allowance")
            # Budget CPU-style scripted monitoring conservatively as an entire
            # thirty-second window; no wall-clock human time is inferred.
            attention[clock] += 30
        outcome = teaching.rollout(model, c.device, scene, owner[task], state, rng,
                                  docking=task == "dock", coaching=coaching)
        records.append(dict(stage=stage, method=label, task_scope=task, seed=scene.seed, **outcome))

    for task in ("stop", "passage"):
        for i in range(len(training[task])):
            episode("teach-ball", "personalized", task, i, memory, coaching=True)
    before_interference = dict(memory.state)
    for task in ("stop", "passage"):
        for i in range(len(test[task])):
            episode("before-docking", "personalized", task, i, memory)
            episode("before-docking", "no-teaching", task, i, neutral)
    for i in range(len(test["dock"])):
        episode("before-docking", "personalized", "dock", i, memory)
    # No advice about the original ball task during interference.
    for i in range(len(training["dock"])):
        episode("teach-dock", "personalized", "dock", i, memory, coaching=True)
    no_dock_update = teaching.Preferences(before_interference)
    for task in teaching.OPTIONS:
        for i in range(len(test[task])):
            episode("after-docking", "personalized", task, i, memory)
            if task == "dock":
                episode("after-docking", "no-update", task, i, no_dock_update)
    result = dict(owner=owner, attention_s=attention, episodes=records,
                  before_interference=before_interference, final_state=memory.state)
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", result)
    print(f"Sealed teaching owner block {index + 1}, selected {memory.state}", flush=True)
    return result


def ratio(rows):
    return [sum(bool(r["success"]) for r in rows), len(rows)]


def summarize(blocks):
    rows = [r for block in blocks for r in block["episodes"]]
    def count(stage, method, *, dock):
        return ratio([r for r in rows if r["stage"] == stage and r["method"] == method
                      and (r["task_scope"] == "dock") == dock])
    ball_before = count("before-docking", "personalized", dock=False)
    untreated = count("before-docking", "no-teaching", dock=False)
    ball_after = count("after-docking", "personalized", dock=False)
    dock_before = count("before-docking", "personalized", dock=True)
    dock_after = count("after-docking", "personalized", dock=True)
    dock_control = count("after-docking", "no-update", dock=True)
    def rate(value):
        return value[0] / max(value[1], 1)
    selection = {}
    for task, options in teaching.OPTIONS.items():
        stage = "after-docking" if task == "dock" else "before-docking"
        selection[task] = {}
        for desired in options:
            subset = [r for r in rows if r["task_scope"] == task and r["stage"] == stage
                      and r["method"] == "personalized" and r["requested"] == desired]
            selection[task][desired] = [sum(r["selected"] == desired for r in subset), len(subset)]
    gain = rate(ball_before) - rate(untreated)
    dock_gain = rate(dock_after) - rate(dock_before)
    return dict(personalized=ball_before, no_teaching=untreated, retained=ball_after,
                dock_before=dock_before, dock_after=dock_after, dock_no_update=dock_control,
                ball_gain=gain, dock_gain=dock_gain, correct_preference=selection,
                success_gate=(gain >= .15 and dock_gain >= .15 and rate(dock_after) >= .70
                              and all(rate(pair) > .5 for s in selection.values() for pair in s.values())))


def execute(c, smoke):
    verify(c, smoke)
    if not smoke:
        with (readiness.ROOT / "events.jsonl").open() as stream:
            for row in map(json.loads, stream):
                if row["type"] == "readiness_point":
                    c.events.emit(row["id"], row["type"], row["phase"],
                                  **{k: v for k, v in row.items() if k not in ("id", "type", "phase", "time")})
    model_path = incumbent_init.execute(c, smoke=smoke)
    model = repair.load_model(model_path, c.device)
    combinations = list(product(("near", "far"), ("left", "right"), ("near", "far")))
    if smoke:
        combinations = [combinations[-1]]
    def panels(role, size, *, qualification):
        ball = timing_campaign.bank(c, f"phase2-ball-{role}", size, qualification=qualification)
        dock = timing_campaign.bank(c, f"phase2-dock-{role}", size, qualification=qualification)
        return {"stop": [scene for scene in ball if scene.task == "stop"],
                "passage": [scene for scene in ball if scene.task == "passage"],
                "dock": [scene for scene in dock if scene.task == "stop"]}
    training = panels("training", 1 if smoke else 3, qualification=False)
    test = panels("test", 1 if smoke else 6, qualification=True)
    c.operation_is("2", "Matched implicit-teaching and docking pilot", len(combinations))
    blocks = []
    for i, choices in enumerate(combinations):
        c.guard()
        owner = dict(zip(teaching.OPTIONS, choices, strict=True))
        blocks.append(owner_block(c, model, i, owner, training, test))
        c.done = i + 1
    summary = summarize(blocks)
    key = "teaching-pilot"
    if storage.sealed(c.root, key) is None:
        with storage.unit(c.root, key) as pending:
            storage.write(pending / "summary.json", summary)
    c.events.emit(key, "teaching_point", "2", **summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not smoke and not summary["success_gate"]:
        raise campaign.Held("Small Phase 2 teaching/docking pilot missed a development target; Phase 3 not launched")
    return ("Phase 2 smoke finished." if smoke
            else "Small Phase 2 development pilot passed; Phase 3 is outside this run.")


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "smoke", "status", "report", "stop"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--clear-stop", action="store_true")
    cli.add_argument("--after-generic", action="store_true", help="Auto-dispatch after the current generic-cue gate")
    args = cli.parse_args(argv)
    smoke = args.action == "smoke"
    root = (args.root or (ROOT.with_name("teaching-smoke-v1") if smoke else ROOT)).resolve()
    notebook = root / "smoke.ipynb" if smoke else long_fit.NOTE
    if args.action == "status":
        print(json.dumps(storage.read(root / "status.json"), indent=2))
        return
    if args.action == "report":
        from .report import publish
        print(publish(root, notebook))
        return
    if args.action == "stop":
        if not (root / "config.json").exists():
            cli.error("No pilot to pause")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    if args.after_generic:
        if smoke:
            cli.error("Smoke is independent of the generic qualification")
        until = time.monotonic() + 3700
        while True:
            prerequisite = storage.read(readiness.ROOT / "status.json")
            state = prerequisite["state"]
            if state == "completed":
                break
            if state != "running" or time.monotonic() >= until:
                raise SystemExit(f"Generic gate did not complete; no dependent compute started ({state})")
            time.sleep(5)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    preceding = storage.read((timing_campaign.ROOT if smoke else readiness.ROOT) / "status.json")["elapsed_hours"]
    with storage.locked(root):
        started = (root / "status.json").exists()
        c = campaign.Campaign(root, notebook, replace(campaign.Recipe(), smoke=smoke,
                              stage_hours=.25 if smoke else preceding + 7.),
                              torch.device("cuda"), args.resume)
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        if not started and not smoke:
            c.past_hours = preceding
        try:
            message = execute(c, smoke)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except campaign.Held as error:
            c.events.emit(f"hold:{time.time_ns()}", "warning", c.phase, severity="hold", message=str(error),
                          needs_intervention=True)
            c.status("held", force=True, message=str(error))
        except Exception as error:
            traceback.print_exc()
            c.events.emit(f"error:{time.time_ns()}", "warning", c.phase, severity="error",
                          message=str(error), needs_intervention=True)
            c.status("error", force=True, message=str(error))
            raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
