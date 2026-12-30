"""Phase 1 readiness: qualify the frozen timing-aware student on the common cue."""

from argparse import ArgumentParser
from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import campaign, generic, long_fit, repair, storage, teacher, timing_campaign, timing_runtime


ROOT = timing_campaign.ROOT.with_name("foundation-generic-v1")


def verify(c, smoke):
    prior = timing_campaign.ROOT
    qualified = storage.sealed(prior, "timing-qualified", verify=True)
    if qualified is None:
        raise RuntimeError("Instructed timing qualification is missing")
    model_path = Path(qualified["selected"])
    if not model_path.is_file() or qualified["sha256"] != storage.digest(model_path):
        raise RuntimeError("Qualified model changed or cannot be found")
    contract = dict(schema=1, smoke=smoke, parent=str(campaign.ROOT), readiness_source=str(prior),
                    model=str(model_path), model_sha256=qualified["sha256"],
                    cue=generic.CUE, defaults={"visible_barrier": "left", "otherwise": "near"},
                    unit=storage.digest(prior / "units/timing-qualified/COMPLETED"),
                    code={name: storage.digest(Path(__file__).with_name(name)) for name in
                          ("readiness.py", "generic.py", "timing_runtime.py", "timing_campaign.py")})
    path = c.root / "repair-contract.json"
    if path.exists() and storage.read(path) != contract:
        raise RuntimeError("Generic cue, qualified model or driver changed")
    if not path.exists():
        storage.write(path, contract)
    return model_path


def passed(results, size=50):
    return (set(results) == set(timing_runtime.PROFILES)
            and all(len(r["counts"]) == 2 and min(n for k, n in r["counts"].values()) >= size
                    and min(k / n for k, n in r["counts"].values()) >= .8
                    and sum(Fraction(k, n) for k, n in r["counts"].values()) / 2 >= Fraction(9, 10)
                    and not r["expiry"] for r in results.values()))


def evaluate(c, model, panel, name, *, factory=None):
    results = {}
    for profile in timing_runtime.PROFILES:
        c.operation_is("1", f"Test common cue: {name} ({profile})", len(panel))
        rows = []
        for i, scene in enumerate(panel):
            c.guard()
            key = f"generic-{name}-{profile}-{i:03d}"
            seal = storage.sealed(c.root, key)
            if seal is None:
                chosen = []
                def route(obs):
                    primitive = generic.owner_neutral_route(obs)
                    chosen.append(primitive)
                    return primitive
                controller = (factory(route) if factory is not None else generic.make_policy(model, c.device, route=route))
                row, _ = timing_runtime.rollout(
                    scene, teacher.CONVENTIONS[scene.task][0], profile,
                    np.random.default_rng(c.seed(f"generic:profile:{scene.seed}:{profile}")),
                    policy=lambda observation, _: controller(observation, generic.CUE))
                row.update(primitive=chosen[0], seed=scene.seed,
                           clean_completion=row["success"] or row["reason"] == "wrong_convention")
                seal = dict(row=row)
                with storage.unit(c.root, key) as folder:
                    storage.write(folder / "summary.json", seal)
                c.fresh_work += 1
            rows.append(seal["row"])
            c.done = i + 1
        counts = {task: (sum(r["clean_completion"] for r in rows if r["task"] == task),
                        sum(r["task"] == task for r in rows)) for task in teacher.CONVENTIONS}
        wrong_task = sum((r["primitive"] in ("left", "right")) != (r["task"] == "passage") for r in rows)
        results[profile] = dict(counts=counts, expiry=sum(r["lease_misses"] for r in rows),
                                wrong_task=wrong_task, contacts=sum(
                                    r["target_contact"] or r["unsafe_contact"] for r in rows))
        c.events.emit(f"generic-{name}-{profile}", "readiness_point", "1", label=name,
                      profile=profile, **results[profile])
        print(f"Generic cue {name} {profile}: {results[profile]}", flush=True)
    return results


def execute(c, smoke):
    model_path = verify(c, smoke)
    model = repair.load_model(model_path, c.device)
    panel = timing_campaign.bank(c, "generic-qualification", 2 if smoke else 50, qualification=True)
    results = evaluate(c, model, panel, "frozen")
    if smoke:
        return "Generic cue smoke completed."
    if not passed(results):
        raise campaign.Held("Common cue did not reach clean-driving targets at both timings")
    if storage.sealed(c.root, "generic-qualified") is None:
        with storage.unit(c.root, "generic-qualified") as folder:
            storage.write(folder / "summary.json", dict(results=results, model_sha256=storage.digest(model_path),
                                                        policy="owner-neutral generic cue v1"))
    c.events.emit("generic-qualified", "gate", "1", message="Common cue preserves neutral driving on fresh layouts.")
    return "Generic cue qualified. Incumbent initialization is the next foundation gate."


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "smoke", "status", "report", "stop"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--notebook", type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--clear-stop", action="store_true")
    args = cli.parse_args(argv)
    smoke = args.action == "smoke"
    root = (args.root or (ROOT.with_name("generic-smoke-v1") if smoke else ROOT)).resolve()
    notebook = (args.notebook or (root / "smoke.ipynb" if smoke else long_fit.NOTE)).resolve()
    if args.action == "status":
        print(json.dumps(storage.read(root / "status.json"), indent=2))
        return
    if args.action == "report":
        from .report import publish
        print(publish(root, notebook))
        return
    if args.action == "stop":
        if not (root / "config.json").exists():
            cli.error("No generic-cue campaign to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    preceding = storage.read(timing_campaign.ROOT / "status.json")["elapsed_hours"]
    with storage.locked(root):
        resumed = (root / "status.json").exists()
        c = campaign.Campaign(root, notebook, replace(campaign.Recipe(), smoke=smoke,
                              stage_hours=.25 if smoke else preceding + 1.),
                              torch.device("cuda"), args.resume)
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        if not resumed and not smoke:
            c.past_hours = preceding
        try:
            message = execute(c, smoke)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except campaign.Held as error:
            c.events.emit(f"hold:{time.time_ns()}", "warning", "1", severity="hold", message=str(error),
                          needs_intervention=True)
            c.status("held", force=True, message=str(error))
        except Exception as error:
            traceback.print_exc()
            c.events.emit(f"error:{time.time_ns()}", "warning", "1", severity="error", message=str(error))
            c.status("error", force=True, message=str(error))
            raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
