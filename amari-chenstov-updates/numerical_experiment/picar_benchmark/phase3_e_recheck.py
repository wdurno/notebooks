"""Recheck the repaired E on the matched Phase 3 profile and gate the screen."""

from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback

import torch

from . import (campaign, incumbent_confirmation, long_fit, phase2_pilot, phase3_calibration,
               phase3_dock_repair, phase3_protocol as protocol, phase3_reprofile, phase3_screen,
               repair, storage, teacher, teaching)
from .phase3_corrections import SettingsConfig
from .phase3_dock_settings import BayCalibration, DockSettings, MIN_VOTES


BASE = phase3_reprofile.ROOT
DOCK_REPAIR = phase3_dock_repair.ROOT
ROOT = BASE.with_name("phase3-screen-v4")
MATCH_TAG = f"{phase3_reprofile.PROFILE_BANK}-00"
GATE_LIMIT_H = .5
TUNE_OWNER = {"stop": "far", "passage": "right", "dock": "far"}


class Agents(phase3_reprofile.ReprofileAgents):
    def __init__(self, c, state, prior, settings, objective, dock):
        super().__init__(c, state, prior, settings, objective)
        self.dock = dock

    def create(self, arm, tag, variant=0):
        if arm != "E":
            return super().create(arm, tag, variant)
        seed = self.c.seed(f"p3:learner:{tag}:{arm}")
        config = replace(self.settings, **phase3_screen.VARIANTS[arm][variant])
        return DockSettings(self.c.device, seed, config=config, calibration=self.dock)


def inputs(c):
    prior = storage.sealed(BASE, "phase3-profile-gate", verify=True)
    docking = storage.sealed(DOCK_REPAIR, "e-dock-repair-verdict", verify=True)
    independent = storage.sealed(phase3_reprofile.PREVIOUS, "owner-independent-calibration", verify=True)
    if (not prior or prior["passed"] or "simple settings" not in prior["message"] or not independent
            or not docking or not docking["passed"]):
        raise campaign.Held("Need the held five-arm profile and successful E-only docking diagnostic")
    # The calibration and motor/reward path for these four arms did not
    # change. Verify individual sealed results, not just the gate aggregate.
    old_arms = {}
    arm_keys = {}
    for arm in protocol.METHODS:
        key = f"p3-{MATCH_TAG}-{arm}-v{prior['variants'][arm]}-result"
        item = storage.sealed(BASE, key, verify=True)
        if item != prior["methods"][arm] or item["owner"] != TUNE_OWNER:
            raise RuntimeError("The original matched profile or its owner assignment changed")
        if arm != "E":
            if not phase3_screen.operational(item):
                raise campaign.Held(f"Cannot reuse {arm}: it did not pass timing and receipt checks")
            old_arms[arm] = item
            arm_keys[key] = storage.digest(BASE / "units" / key / "COMPLETED")
    banks, bank_keys = {}, {}
    for role in ("train", "test", "dock-train", "dock-test"):
        key = f"bank-p3-{MATCH_TAG}-{role}"
        sealed = storage.sealed(BASE, key, verify=True)
        banks[role] = [teacher.Layout(**s) for s in sealed["accepted"]]
        bank_keys[key] = storage.digest(BASE / "units" / key / "COMPLETED")
    training, test = ({task: [x for x in banks[k] if x.task == task] for task in ("stop", "passage")}
                      for k in ("train", "test"))
    training["dock"] = [s for s in banks["dock-train"] if s.task == "stop"]
    test["dock"] = [s for s in banks["dock-test"] if s.task == "stop"]

    source = incumbent_confirmation.ROOT
    path = phase2_pilot.qualified_model(source)
    replay, _, receipt = phase3_calibration.exploration_inputs(phase3_screen.EXPLORATION_SOURCE)
    if receipt != independent["exploratory"]:
        raise RuntimeError("The RLPD prior differs from the matched profile")
    settings = dict(independent["settings"])
    for k in ("near_span", "far_span"):
        settings[k] = tuple(settings[k])
    objective = phase3_reprofile.PREVIOUS / "units/owner-independent-calibration/objective.pt"
    init = source / "units/incumbent-initialized"
    contract = dict(schema=1, parent=str(campaign.ROOT), incumbent_confirmation=str(source),
                    teaching_root=str(phase2_pilot.ROOT), phase3_recheck_of=str(BASE),
                    dock_repair_root=str(DOCK_REPAIR), a_after_issue_root=str(phase3_reprofile.TIMING),
                    benchmark_model_sha256=storage.digest(path), initial=storage.digest(init / "COMPLETED"),
                    earlier_gate=storage.digest(BASE / "units/phase3-profile-gate/COMPLETED"),
                    calibrated=storage.digest(objective.parent / "COMPLETED"),
                    docking=storage.digest(DOCK_REPAIR / "units/e-dock-repair-verdict/COMPLETED"),
                    reused_arms=arm_keys, matched_banks=bank_keys, tune_owner=TUNE_OWNER,
                    incumbent_lift_required=True, phase4=False, added_profile_limit_h=GATE_LIMIT_H,
                    screen_limit_h=phase3_screen.SCREEN_HOURS,
                    code={p.name: storage.digest(p) for p in sorted(Path(__file__).parent.glob("phase3_*.py"))})
    file = c.root / "repair-contract.json"
    if file.exists() and storage.read(file) != contract:
        raise RuntimeError("The E recheck or screen inputs changed")
    if not file.exists():
        storage.write(file, contract)
    with (phase2_pilot.ROOT / "events.jsonl").open() as events:
        for line in map(json.loads, events):
            if line["type"] in ("readiness_point", "teaching_point"):
                c.events.emit(line["id"], line["type"], line["phase"],
                              **{k: v for k, v in line.items() if k not in ("id", "type", "phase", "time")})
    state = torch.load(init / "state.pt", weights_only=True, map_location="cpu")
    agents = Agents(c, state, replay, SettingsConfig(**settings),
                    torch.load(objective, weights_only=True, map_location="cpu"), BayCalibration(**docking["calibration"]))
    return repair.load_model(path, c.device), agents, prior, old_arms, (training, test)


def evidence(row, *, opposite):
    val = row["outcomes"]["short"]
    sign, desired = (-1, "near") if opposite else (1, "far")
    response = val["ball"] >= .70 and val["dock"] >= .70 if opposite else phase3_screen.pilot_evidence(row)
    complete = dict(operational=phase3_screen.operational(row), response=response,
                    directions=phase3_screen.settings_direction(row, sign),
                    dock_votes=val["stats"]["dock_evidence"][desired] >= MIN_VOTES)
    return dict(**complete, passed=all(complete.values()), ball_before=val["initial_ball"],
                ball_retained=val["ball"], dock_before=val["dock_before"], dock_final=val["dock"],
                votes=val["stats"]["votes_by_task"], docking_votes=val["stats"]["dock_evidence"])


def recheck(c, model, agents, previous, old, banks, preceding):
    key = "phase3-profile-gate"
    stored = storage.sealed(c.root, key, verify=True)
    if stored is not None:
        if not stored["passed"]:
            raise campaign.Held(stored["message"])
        return stored
    c.operation_is("3A", "Recheck E on the original paired profile", 2, rate_unit="checks")
    variants = previous["variants"]
    row = phase3_screen.history(c, model, agents, arm="E", variant=variants["E"], tag=MATCH_TAG,
                                owner=TUNE_OWNER, banks=banks)
    matched = evidence(row, opposite=False)
    print(f"E matched recheck: {matched}", flush=True)
    opposite = opposed = None
    if matched["passed"]:
        owner = dict(zip(teaching.OPTIONS, ("near", "left", "near"), strict=True))
        opposite = phase3_screen.block(c, model, agents, bank="profile-e-recheck-opposed", index=0, variants=variants,
                                       methods=("E",), owner=owner)["E"]
        opposed = evidence(opposite, opposite=True)
        print(f"E opposed recheck: {opposed}", flush=True)
    spent = c.past_hours + (time.monotonic() - c.start)/3600 - preceding
    extra_e = max(0., row["cost"]["wall_s"] - previous["methods"]["E"]["cost"]["wall_s"])
    forecast = previous["forecast_hours"] - previous["spent_hours"] + spent + 1.3*8*extra_e/3600
    free = phase3_screen.storage_free(c.root)
    size = sum(f.stat().st_size for f in c.root.rglob("*") if f.is_file())
    reserve = previous["projected_peak_reserve_gib"] + 10*size/campaign.GIB
    failures = []
    if not matched["passed"]:
        failures.append("E did not qualify on the matched profile")
    elif not opposed["passed"]:
        failures.append("E did not qualify in the opposing-preference check")
    if forecast > phase3_screen.SCREEN_HOURS:
        failures.append("projected time exceeds the Phase 3 cap")
    if free < reserve:
        failures.append("insufficient SSD headroom")
    if c.past_hours + (time.monotonic() - c.start)/3600 >= c.recipe.stage_hours:
        failures.append("added profile allowance expired")
    message = ("Phase 3A passed with repaired E; testing A for retained lift first."
               if not failures else "Phase 3A held: " + "; ".join(failures) + ".")
    result = dict(passed=not failures, message=message, forecast_hours=forecast, spent_hours=spent,
                  free_gib=free, projected_peak_reserve_gib=reserve, variants=variants, methods={**old, "E": row},
                  reuse=list(old), matched_e=matched, opposed_e=opposed, opposite_e=opposite)
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", result)
    c.events.emit(key, "gate", "3A", message=message)
    print(f"{message} Projected total {forecast:.2f} active hours.", flush=True)
    if failures:
        raise campaign.Held(message)
    return result


def execute(c, preceding, start):
    if storage.sealed(c.root, "phase3-profile-gate", verify=True) is None:
        c.recipe = replace(c.recipe, stage_hours=min(c.recipe.stage_hours, start + GATE_LIMIT_H))
    c.operation_is("3A", "Verify A-D profile and the repaired E docking receipt", 1)
    model, agents, prior, old, banks = inputs(c)
    gate = recheck(c, model, agents, prior, old, banks, preceding)
    return phase3_screen.screen(c, model, agents, preceding, gate, require_a_lift=True, tune_owner=TUNE_OWNER)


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
            cli.error("No E recheck to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    sources = (BASE, DOCK_REPAIR, phase3_reprofile.PREVIOUS, phase3_reprofile.TIMING,
               phase3_screen.EXPLORATION_SOURCE, phase2_pilot.ROOT, incumbent_confirmation.ROOT, campaign.ROOT)
    if any(root == s or s in root.parents for s in sources):
        cli.error("Use a new artifact root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    diagnostic = storage.read(DOCK_REPAIR / "status.json")
    phase2 = storage.read(phase2_pilot.ROOT / "status.json")
    if diagnostic["state"] != "completed" or storage.read(BASE / "status.json")["state"] != "held":
        cli.error("The E-only diagnostic must be complete and the old profile held")
    preceding, start = phase2["elapsed_hours"], diagnostic["elapsed_hours"]
    with storage.locked(root):
        started = (root / "status.json").exists()
        if started and storage.read(root / "status.json")["state"] == "completed":
            cli.error("Phase 3 already completed")
        recipe = replace(campaign.Recipe(), stage_hours=preceding + phase3_screen.SCREEN_HOURS)
        c = campaign.Campaign(root, long_fit.NOTE, recipe, torch.device("cuda"), args.resume)
        if not started:
            c.past_hours = start
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        try:
            message = execute(c, preceding, start)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except Exception as error:
            kind = "held" if isinstance(error, campaign.Held) else "error"
            if kind == "error":
                traceback.print_exc()
            c.events.emit(f"phase3-e-recheck:{time.time_ns()}", "warning", c.phase, severity=kind,
                          message=str(error), needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if kind == "error":
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
