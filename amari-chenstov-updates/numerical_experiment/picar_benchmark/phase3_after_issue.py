"""Phase 3A diagnostic: measure A's incumbent fit behind an accepted command."""

from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import (campaign, incumbent_confirmation, long_fit, phase2_pilot, phase3_protocol as protocol,
               phase3_screen, repair, storage, teacher, timing_runtime)
from .phase3_incumbent import Incumbent


BASE = phase3_screen.ROOT
ROOT = BASE.with_name("phase3-a-after-issue-v1")
PERSONALIZATION = 720
DOCKING = 240
TIME_LIMIT_H = .5


def inputs(c):
    held = storage.sealed(BASE, "phase3-profile-gate", verify=True)
    if not held or held["passed"] or "latency/receipt gate failed: A" not in held["message"]:
        raise campaign.Held("Need the existing incumbent delivery failure")
    model_path = phase2_pilot.qualified_model(incumbent_confirmation.ROOT)
    init = incumbent_confirmation.ROOT / "units/incumbent-initialized"
    keys = ("bank-p3-profile-00-train", "bank-p3-profile-00-dock-train", "p3-profile-00-A-v0-result",
            "phase3-profile-gate")
    receipts = {key: storage.sealed(BASE, key, verify=True) for key in keys}
    if not all(receipts.values()):
        raise RuntimeError("Profile input receipts are incomplete")
    path = c.root / "repair-contract.json"
    here = Path(__file__).parent
    sources = ("phase3_after_issue.py", "phase3_sim.py", "phase3_protocol.py", "phase3_incumbent.py",
               "timing_runtime.py", "incumbent.py", "teacher.py", "generic.py")
    data = dict(schema=1, parent=str(campaign.ROOT), incumbent_confirmation=str(incumbent_confirmation.ROOT),
                teaching_root=str(phase2_pilot.ROOT), phase3_baseline=str(BASE),
                source={key: storage.digest(BASE / "units" / key / "COMPLETED") for key in keys},
                code={name: storage.digest(here / name) for name in sources},
                model_sha256=storage.digest(model_path), start_sha256=storage.digest(init / "COMPLETED"),
                personalization=PERSONALIZATION, docking=DOCKING, method="A default; fit behind receipt",
                period_s=1., observation_age_s=timing_runtime.MAX_OBSERVATION_AGE_S,
                refresh_s=timing_runtime.REFRESH_S, lease_s=timing_runtime.LEASE_S, phase3_dispatch=False)
    if path.exists() and storage.read(path) != data:
        raise RuntimeError("Incumbent timing test dependencies changed")
    if not path.exists():
        storage.write(path, data)
    with (phase2_pilot.ROOT / "events.jsonl").open() as events:
        for row in map(json.loads, events):
            if row["type"] in ("readiness_point", "teaching_point"):
                c.events.emit(row["id"], row["type"], row["phase"],
                              **{k: v for k, v in row.items() if k not in ("id", "type", "phase", "time")})
    ball = [teacher.Layout(**row) for row in receipts[keys[0]]["accepted"]]
    dock = [teacher.Layout(**row) for row in receipts[keys[1]]["accepted"]]
    train = {task: [scene for scene in ball if scene.task == task] for task in ("stop", "passage")}
    train["dock"] = [scene for scene in dock if scene.task == "stop"]
    return (model_path, torch.load(init / "state.pt", map_location="cpu", weights_only=True), train,
            receipts[keys[2]]["owner"])


def summarize(rows, stats, recipe):
    if not all(protocol.verify_trace(row) for row in rows):
        raise RuntimeError("A timing diagnostic cannot use invalid or uncharged controls")
    n = sum(row["ticks"] for row in rows)
    samples = sum(tick["sampled"] for row in rows for tick in row["trace"])
    fit_s = [s for row in rows for s in row["fit_windows_s"]]
    spill_s = [s for row in rows for s in row["spill_windows_s"]]
    p99 = float(np.quantile([s for row in rows for s in row["service_s"]], .99))
    late = sum(row["late"] for row in rows)
    expiries = sum(row["lease_misses"] for row in rows)
    updates_complete = (stats["acquired"] == samples == sum(row["trained"] for row in rows)
                        and stats["fits"] == recipe.rounds * samples
                        and stats["retired"] == max(0, samples - recipe.capacity))
    return dict(ticks=n, late=late, expiry=expiries, p99_service_s=p99, p99_fit_s=float(np.quantile(fit_s, .99))
                if fit_s else None, fits_after_issue=len(fit_s), spills=sum(s > 0 for s in spill_s),
                max_spill_s=max(spill_s, default=0.), terminal_fit_s=sum(row["terminal_fit_s"] for row in rows),
                fit_accounting_ok=updates_complete, stats=stats,
                passed=bool(p99 < 1. and max(late, expiries) <= .01 * n and updates_complete
                            and stats["fd_fits"] and stats["ewc_fits"] and stats["retired"]))


def execute(c):
    c.operation_is("3A", "Verify baseline for the A-only timing diagnostic", 1)
    model_path, state, banks, owner = inputs(c)
    model = repair.load_model(model_path, c.device)
    seed = c.seed("p3:learner:profile-00:A")
    agent = Incumbent(c.device, seed, state)
    path = "a-after-issue"
    for name, n in (("teach", PERSONALIZATION), ("dock", DOCKING)):
        protocol.train(c, model, agent, tag="profile-00", path=path, stage=name,
                       training=banks, owner=owner, total=n, issue_first=True)
    rows = []
    for stage, count in (("teach", PERSONALIZATION), ("dock", DOCKING)):
        for start, _ in protocol._stage_windows(count):
            kept = storage.sealed(c.root, f"{path}-{stage}-{start:04d}", verify=True)
            rows.extend(kept["rows"])
    summary = summarize(rows, agent.stats(), agent.learner.recipe)
    if summary["ticks"] != PERSONALIZATION + DOCKING:
        raise RuntimeError("The timing diagnostic did not exercise its registered workload")
    key = "a-after-issue-verdict"
    if storage.sealed(c.root, key, verify=True) is None:
        with storage.unit(c.root, key) as pending:
            torch.save(agent.state_dict(), pending / "state.pt")
            storage.write(pending / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise campaign.Held("A-only post-delivery fit missed the timing or learner-accounting target. Phase 3 remains held.")
    return "A-only post-delivery fit passed the timing and learning checks. No full profile or screen was dispatched."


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
            cli.error("No A-only timing diagnostic to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    if any(root == p or p in root.parents for p in (BASE, phase3_screen.EXPLORATION_SOURCE, phase2_pilot.ROOT,
                                                   incumbent_confirmation.ROOT, campaign.ROOT)):
        cli.error("The timing diagnostic needs a separate output root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    baseline = storage.read(BASE / "status.json")
    predecessor = storage.read(phase2_pilot.ROOT / "status.json")
    if baseline["state"] != "held":
        cli.error("The original Phase 3 profile must be held")
    preceding = baseline["elapsed_hours"]
    cap = min(preceding + TIME_LIMIT_H, predecessor["elapsed_hours"] + phase3_screen.PROFILE_HOURS)
    with storage.locked(root):
        started = (root / "status.json").exists()
        if started and storage.read(root / "status.json")["state"] == "completed":
            cli.error("A-only timing diagnostic already complete")
        c = campaign.Campaign(root, long_fit.NOTE, replace(campaign.Recipe(), stage_hours=cap),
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
            c.events.emit(f"a-timing:{time.time_ns()}", "warning", "3A", severity=kind, message=str(error),
                          needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if kind == "error":
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
