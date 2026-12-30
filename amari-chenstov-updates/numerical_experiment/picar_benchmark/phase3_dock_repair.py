"""Bounded E-only docking calibration and opposing-setting diagnostic."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import time
import traceback

import torch

from . import (campaign, incumbent_confirmation, long_fit, phase2_pilot, phase3_protocol as protocol,
               phase3_reprofile, phase3_screen, phase3_sim, repair, storage, teacher, timing_campaign)
from .phase3_corrections import SettingsConfig
from .phase3_dock_settings import BayCalibration, DockDwell, DockSettings, MIN_VOTES, choose_bay
from .phase3_types import pack


BASE = phase3_reprofile.ROOT
COLOR_AUDIT = BASE.with_name("phase3-e-dock-repair-v1")
ROOT = BASE.with_name("phase3-e-dock-repair-v2")
CALIBRATION_LAYOUTS = 16
PRACTICE_LAYOUTS = 6
TEST_LAYOUTS = 12
LIMIT_HOURS = .5


def prerequisites(c):
    base = storage.sealed(BASE, "phase3-profile-gate", verify=True)
    cal = storage.sealed(phase3_reprofile.PREVIOUS, "owner-independent-calibration", verify=True)
    if not base or base["passed"] or "simple settings" not in base["message"] or not cal:
        raise campaign.Held("Expected the sealed reprofile with the E docking hold")
    tag = f"p3-{phase3_reprofile.PROFILE_BANK}-00-E-v1-teach-"
    last = f"{protocol.CHUNK * ((protocol.SHORT - 1)//protocol.CHUNK):04d}"
    suffix = tag + last
    if storage.sealed(BASE, suffix, verify=True) is None:
        raise RuntimeError("The sealed E ball state is missing")
    state = torch.load(BASE / "units" / suffix / "state.pt", map_location="cpu", weights_only=True)
    ready = incumbent_confirmation.ROOT
    model = phase2_pilot.qualified_model(ready)
    here = Path(__file__).parent
    source = phase3_reprofile.PREVIOUS / "units/owner-independent-calibration/COMPLETED"
    contract = dict(schema=1, parent=str(campaign.ROOT), incumbent_confirmation=str(ready),
                    teaching_root=str(phase2_pilot.ROOT), phase3_baseline=str(BASE),
                    a_after_issue_root=str(phase3_reprofile.TIMING), dock_repair=True,
                    color_audit=storage.digest(COLOR_AUDIT / "units/e-dock-sensor-calibration/COMPLETED"),
                    sealed_hold=storage.digest(BASE / "units/phase3-profile-gate/COMPLETED"),
                    ball_state=storage.digest(BASE / "units" / suffix / "COMPLETED"), ball_calibration=storage.digest(source),
                    model_sha256=storage.digest(model), paired_layouts=[CALIBRATION_LAYOUTS, PRACTICE_LAYOUTS, TEST_LAYOUTS],
                    ticks=protocol.DOCK, attention_s=120, phase3_dispatch=False,
                    code={p.name: storage.digest(p) for p in sorted(here.glob("phase3_*.py"))})
    file = c.root / "repair-contract.json"
    if file.exists() and storage.read(file) != contract:
        raise RuntimeError("The E repair inputs or settings changed")
    if not file.exists():
        storage.write(file, contract)
    with (phase2_pilot.ROOT / "events.jsonl").open() as log:
        for line in map(json.loads, log):
            if line["type"] in ("readiness_point", "teaching_point"):
                c.events.emit(line["id"], line["type"], line["phase"],
                              **{k: v for k, v in line.items() if k not in ("id", "type", "phase", "time")})
    kwargs = {**cal["settings"], "min_votes": 1}
    for key in ("near_span", "far_span"):
        kwargs[key] = tuple(kwargs[key])
    return repair.load_model(model, c.device), SettingsConfig(**kwargs), {k: state["votes"][k]
                                                                        for k in ("stop", "passage")}


def bank(c, role, count):
    return [x for x in timing_campaign.bank(c, f"p3-dock-e-v2-{role}", count, qualification=role == "test")
            if x.task == "stop"]


def calibrate(c, model):
    key = "e-dock-sensor-calibration"
    sealed = storage.sealed(c.root, key, verify=True)
    if sealed is None:
        scenes = bank(c, "calibration", CALIBRATION_LAYOUTS)
        c.operation_is("3A", "Collect paired clean docking demos for E", 2 * len(scenes), rate_unit="episodes")
        rows = []
        for index, scene in enumerate(scenes):
            for option, choice in enumerate(("near", "far")):
                c.guard()
                label_key = f"e-bay-demo-{index:02d}-{choice}"
                result = storage.sealed(c.root, label_key, verify=True)
                if result is None:
                    observed, transitions = phase3_sim.rollout(model, c.device, scene, choice, protocol.Fixed(option),
                        c.seed(f"dock-demo:{scene.seed}"), phase="dock-calibration", docking=True, retain=True,
                        demonstrate=True)
                    if not protocol.verify_trace(observed):
                        raise RuntimeError("Invalid receipt in a docking calibration demonstration")
                    dwell, signature = DockDwell(), None
                    for transition in transitions:
                        signature = dwell.push(transition)
                    result = dict(seed=scene.seed, choice=choice, signature=signature if observed["success"] else None,
                                  success=observed["success"], reason=observed["reason"], n=len(transitions))
                    with storage.unit(c.root, label_key) as pending:
                        torch.save([pack(r) for r in transitions], pending / "transitions.pt")
                        storage.write(pending / "summary.json", result)
                    c.fresh_work += 1
                rows.append(result)
                c.done = len(rows)
        fitted, checks = choose_bay(rows)
        sealed = dict(fitted=None if fitted is None else asdict(fitted), checks=checks, rows=rows)
        with storage.unit(c.root, key) as pending:
            storage.write(pending / "summary.json", sealed)
        print("E docking calibration:", json.dumps(dict(fitted=sealed["fitted"], checks=checks)), flush=True)
    if sealed["fitted"] is None:
        raise campaign.Held("Neither public camera cue separated docking stops on held-out calibration layouts")
    return BayCalibration(**sealed["fitted"])


def trial(c, model, choice, settings, calibration, ball, training, test):
    key = f"e-dock-{choice}-trial"
    old = storage.sealed(c.root, key, verify=True)
    if old is not None:
        return old
    tag = "e-dock-v2-paired"
    agent = DockSettings(c.device, c.seed(tag), config=settings, calibration=calibration)
    agent.votes.update(ball)
    # A diagnostic challenge, not information given to the learner: each
    # initialized setting is tested against the opposing teacher's target.
    agent.votes["dock"] = MIN_VOTES if choice == "near" else 0
    owner = {"dock": choice}

    def evaluate(name):
        before = agent.state_dict()
        result = protocol.assess(c, model, agent, key=f"{key}-{name}", tag=tag, test=test,
                                 owner=owner, tasks=("dock",))
        if not phase3_screen.same(before, agent.state_dict()) or result["cost"]["attention"]:
            raise RuntimeError("A frozen docking test updated the learner or consumed teacher time")
        return result["groups"]["dock"]

    start = evaluate("before")
    fit = protocol.train(c, model, agent, tag=tag, path=key, stage="dock", training=training,
                         owner=owner, total=protocol.DOCK)
    end = evaluate("after")
    traces = [storage.sealed(c.root, f"{key}-dock-{s:04d}", verify=True)
              for s, _ in protocol._stage_windows(protocol.DOCK)]
    if not all(protocol.verify_trace(r) for unit in traces for r in unit["rows"]):
        raise RuntimeError("Docking correction trace failed its receipt audit")
    current = agent.stats()
    if any(current["votes_by_task"][k] != v for k, v in ball.items()):
        raise RuntimeError("Docking unexpectedly changed a ball setting")
    rate = end["correct"]/end["n"]
    gain = rate - start["correct"]/start["n"]
    controlled = fit["attention"] <= 120 and all(m["invalid"] == 0 and m["p99_s"] < 1.
                 and max(m["late"], m["expiry"]) <= m["ticks"]*.01 for m in (fit, start, end))
    result = dict(choice=choice, initialized="far" if choice == "near" else "near", before=start, after=end,
                  gain=gain, attention_s=fit["attention"], trained_ticks=fit["ticks"], delivered=fit["delivered"],
                  learner=current, passed=bool(controlled and rate >= .70 and gain >= .15
                                                and current["dock_evidence"][choice] >= MIN_VOTES))
    print(f"E docking {choice}: {start['correct']}/{start['n']} -> {end['correct']}/{end['n']}; "
          f"votes {current['dock_evidence']}; attention {fit['attention']} s", flush=True)
    with storage.unit(c.root, key) as pending:
        torch.save(agent.state_dict(), pending / "state.pt")
        storage.write(pending / "summary.json", result)
    return result


def execute(c):
    c.operation_is("3A", "Verify held reprofile and existing E ball preferences", 1)
    model, settings, ball = prerequisites(c)
    calibration = calibrate(c, model)
    c.events.emit("e-dock-calibration", "gate", "3A",
                  message=f"Dock calibration accepted the {calibration.channel} camera cue.")
    practice = {"dock": bank(c, "practice", PRACTICE_LAYOUTS)}
    test = {"dock": bank(c, "test", TEST_LAYOUTS)}
    protocol.audit_banks(c)
    results = [trial(c, model, choice, settings, calibration, ball, practice, test) for choice in ("far", "near")]
    summary = dict(calibration=asdict(calibration), trials=results, passed=all(r["passed"] for r in results),
                   dispatch=False)
    if storage.sealed(c.root, "e-dock-repair-verdict", verify=True) is None:
        with storage.unit(c.root, "e-dock-repair-verdict") as pending:
            storage.write(pending / "summary.json", summary)
    if not summary["passed"]:
        raise campaign.Held("The targeted E docking test missed at least one direction's gate. Phase 3 remains held.")
    return "E passed both opposed docking checks. The Phase 3 screen was not dispatched."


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
            cli.error("No E-only docking diagnostic to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    sources = (BASE, COLOR_AUDIT, phase3_reprofile.PREVIOUS, phase3_reprofile.TIMING, phase3_screen.EXPLORATION_SOURCE,
               phase2_pilot.ROOT, incumbent_confirmation.ROOT, campaign.ROOT)
    if any(root == p or p in root.parents for p in sources):
        cli.error("Use a new root, not a prerequisite run")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    baseline = storage.read(BASE / "status.json")
    audit = storage.read(COLOR_AUDIT / "status.json")
    phase2 = storage.read(phase2_pilot.ROOT / "status.json")
    if baseline["state"] != "held":
        cli.error("The original five-method reprofile must be held")
    if audit["state"] != "paused":
        cli.error("The original color-audit attempt must be paused")
    preceding = baseline["elapsed_hours"]
    limit = min(preceding + LIMIT_HOURS, phase2["elapsed_hours"] + phase3_screen.SCREEN_HOURS)
    with storage.locked(root):
        started = (root / "status.json").exists()
        if started and storage.read(root / "status.json")["state"] == "completed":
            cli.error("E-only diagnostic already complete")
        c = campaign.Campaign(root, long_fit.NOTE, replace(campaign.Recipe(), stage_hours=limit),
                              torch.device("cuda"), args.resume)
        if not started:
            c.past_hours = audit["elapsed_hours"]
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
            c.events.emit(f"e-dock:{time.time_ns()}", "warning", "3A", severity=kind, message=str(error),
                          needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if kind == "error":
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
