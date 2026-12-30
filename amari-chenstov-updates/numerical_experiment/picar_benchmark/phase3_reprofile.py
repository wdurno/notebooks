"""Plan 24 five-arm reprofile after A's sealed post-delivery timing pass."""

from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback

import torch

from . import (campaign, incumbent_confirmation, long_fit, phase2_pilot, phase3_after_issue,
               phase3_calibration, phase3_screen, repair, storage)
from .phase3_corrections import SettingsConfig


PREVIOUS = phase3_after_issue.BASE
TIMING = phase3_after_issue.ROOT
ROOT = PREVIOUS.with_name("phase3-screen-v3")
PROFILE_BANK = "profile-post-issue"
START = {"A": 1, "B": 0, "C": 0, "D": 0, "E": 1}


class ReprofileAgents(phase3_screen.Agents):
    issue_first = True

    def __init__(self, c, state, prior, settings, objective):
        self.c, self.state, self.prior = c, state, prior
        self.settings, self.objective = settings, objective


def prerequisites(c):
    timing = storage.sealed(TIMING, "a-after-issue-verdict", verify=True)
    prior_gate = storage.sealed(PREVIOUS, "phase3-profile-gate", verify=True)
    calibration = storage.sealed(PREVIOUS, "owner-independent-calibration", verify=True)
    teaching = storage.sealed(phase2_pilot.ROOT, "teaching-pilot", verify=True)
    if (not timing or not timing["passed"] or not timing["fit_accounting_ok"]
            or not prior_gate or prior_gate["passed"] or not calibration
            or not teaching or not teaching["success_gate"]):
        raise campaign.Held("The sealed incumbent timing pass and previous calibration are required")
    source = incumbent_confirmation.ROOT
    model_path = phase2_pilot.qualified_model(source)
    replay, _, receipt = phase3_calibration.exploration_inputs(phase3_screen.EXPLORATION_SOURCE)
    if calibration["exploratory"] != receipt:
        raise RuntimeError("Exploratory replay differs from the prior profile")
    settings = dict(calibration["settings"])
    for key in ("near_span", "far_span"):
        settings[key] = tuple(settings[key])
    objective = PREVIOUS / "units/owner-independent-calibration/objective.pt"
    init = source / "units/incumbent-initialized"
    contract = dict(schema=1, parent=str(campaign.ROOT), incumbent_confirmation=str(source),
                    teaching_root=str(phase2_pilot.ROOT), phase3_reprofile_of=str(PREVIOUS),
                    a_after_issue_root=str(TIMING), model_sha256=storage.digest(model_path),
                    calibration=storage.digest(objective.parent / "COMPLETED"),
                    a_update_receipt=storage.digest(TIMING / "units/a-after-issue-verdict/COMPLETED"),
                    starting_state=storage.digest(init / "COMPLETED"), profile_bank=PROFILE_BANK,
                    previous_gate=storage.digest(PREVIOUS / "units/phase3-profile-gate/COMPLETED"),
                    initial_variants=START, variants={k: list(v) for k, v in phase3_screen.VARIANTS.items()},
                    issue_first=["A"], profile_hours=phase3_screen.PROFILE_HOURS,
                    screen_hours=phase3_screen.SCREEN_HOURS, phase4=False,
                    code={p.name: storage.digest(p) for p in sorted(Path(__file__).parent.glob("phase3_*.py"))})
    path = c.root / "repair-contract.json"
    if path.exists() and storage.read(path) != contract:
        raise RuntimeError("Reprofile dependencies, code, or settings changed")
    if not path.exists():
        storage.write(path, contract)
    with (phase2_pilot.ROOT / "events.jsonl").open() as file:
        for row in map(json.loads, file):
            if row["type"] in ("readiness_point", "teaching_point"):
                c.events.emit(row["id"], row["type"], row["phase"],
                              **{k: v for k, v in row.items() if k not in ("id", "type", "phase", "time")})
    state = torch.load(init / "state.pt", weights_only=True, map_location="cpu")
    agents = ReprofileAgents(c, state, replay, SettingsConfig(**settings),
                             torch.load(objective, weights_only=True, map_location="cpu"))
    # Default cadence needed roughly this much fit time in the 960-tick
    # probe. Add 25% headroom and the preceding A round's evaluation cost.
    old_a = prior_gate["methods"]["A"]["cost"]
    a_default = 4200 * 1.25 * timing["p99_fit_s"] + old_a["eval_ticks"] * .09
    return repair.load_model(model_path, c.device), agents, a_default


def execute(c, preceding):
    if storage.sealed(c.root, "phase3-profile-gate", verify=True) is None:
        c.recipe = replace(c.recipe, stage_hours=preceding + phase3_screen.PROFILE_HOURS)
    c.operation_is("3A", "Verify the sealed A timing pass and calibration reuse", 1)
    model, agents, a_default = prerequisites(c)
    gate = phase3_screen.profile(c, model, agents, preceding, bank=PROFILE_BANK, initial_variants=START,
                                attempt_repair=False, a_default_seconds=a_default)
    return phase3_screen.screen(c, model, agents, preceding, gate)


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
            cli.error("No Phase 3 reprofile to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    inputs = (PREVIOUS, TIMING, phase3_screen.EXPLORATION_SOURCE, phase2_pilot.ROOT,
              incumbent_confirmation.ROOT, campaign.ROOT)
    if any(root == p or p in root.parents for p in inputs):
        cli.error("The reprofile requires a separate output root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    source = storage.read(TIMING / "status.json")
    phase2 = storage.read(phase2_pilot.ROOT / "status.json")
    if source["state"] != "completed" or phase2["state"] != "completed":
        cli.error("The A-only timing diagnostic and Phase 2 must be completed")
    preceding = phase2["elapsed_hours"]
    with storage.locked(root):
        started = (root / "status.json").exists()
        if started and storage.read(root / "status.json")["state"] == "completed":
            cli.error("Phase 3 already completed")
        recipe = replace(campaign.Recipe(), stage_hours=preceding + phase3_screen.SCREEN_HOURS)
        c = campaign.Campaign(root, long_fit.NOTE, recipe, torch.device("cuda"), args.resume)
        if not started:
            c.past_hours = source["elapsed_hours"]
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        try:
            message = execute(c, preceding)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except Exception as error:
            kind = "held" if isinstance(error, campaign.Held) else "error"
            if kind == "error":
                traceback.print_exc()
            c.events.emit(f"reprofile:{time.time_ns()}", "warning", c.phase, severity=kind, message=str(error),
                          needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if kind == "error":
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
