"""Repair A's action provenance, compare TD targets, and conditionally screen."""

from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback

import torch

from . import (campaign, incumbent_confirmation, long_fit, phase2_pilot, phase3_calibration,
               phase3_e_recheck, phase3_protocol as protocol, phase3_reprofile, phase3_screen,
               repair, storage)
from .phase3_a_learner import BACKUPS, RepairedIncumbent
from .phase3_corrections import SettingsConfig
from .phase3_dock_settings import BayCalibration
from .phase3_sim import rollout
from .phase3_types import Frame


PREVIOUS = phase3_e_recheck.ROOT
COLD_START = PREVIOUS.with_name("phase3-a-repair-v1")
ROOT = PREVIOUS.with_name("phase3-a-repair-v2")
REPAIR_HOURS = 1.25
CADENCE = 4
TAG = "tune-00"


class Agents(phase3_e_recheck.Agents):
    def create(self, arm, tag, variant=0):
        if arm != "A":
            return super().create(arm, tag, variant)
        return RepairedIncumbent(self.c.device, self.c.seed(f"p3:learner:{tag}:A"), self.state,
                                 backup=BACKUPS[variant], update_every=CADENCE)


def inputs(c):
    previous = storage.sealed(PREVIOUS, "phase3-profile-gate", verify=True)
    held = storage.sealed(PREVIOUS, "phase3-a-informativeness", verify=True)
    docking = storage.sealed(phase3_e_recheck.DOCK_REPAIR, "e-dock-repair-verdict", verify=True)
    calibration_root = phase3_reprofile.PREVIOUS
    calibration = storage.sealed(calibration_root, "owner-independent-calibration", verify=True)
    if not previous or not previous["passed"] or not held or held["passed"] or not docking or not docking["passed"]:
        raise campaign.Held("The successful E gate and held A tuning receipts are required")
    source = incumbent_confirmation.ROOT
    model_path = phase2_pilot.qualified_model(source)
    init = source / "units/incumbent-initialized"
    if storage.sealed(source, "incumbent-initialized", verify=True) is None:
        raise RuntimeError("Missing sealed incumbent initialization")
    prior, _, receipt = phase3_calibration.exploration_inputs(phase3_screen.EXPLORATION_SOURCE)
    if not calibration or receipt != calibration["exploratory"]:
        raise RuntimeError("The owner-independent replay or calibration differs")
    settings = dict(calibration["settings"])
    for name in ("near_span", "far_span"):
        settings[name] = tuple(settings[name])
    objective_path = calibration_root / "units/owner-independent-calibration/objective.pt"
    here = Path(__file__).parent
    files = list(here.glob("phase3_*.py")) + [here / name for name in (
        "incumbent.py", "generic.py", "teaching.py", "timing_runtime.py", "repair.py")]
    files += [campaign.PROJECT / name for name in (
        "numerical_experiment/picar_stm_shape/learner.py", "numerical_experiment/picar_stm_shape/model.py",
        "numerical_experiment/picar_head_awac/learner.py", "numerical_experiment/picar_head_awac/model.py",
        "numerical_experiment/picar_head_awac/likelihood.py",
        "numerical_experiment/picar_alignment_coverage/archive.py",
        "numerical_experiment/picar_solver_repair/numerics.py")]
    contract = dict(schema=1, a_repair=True, parent=str(campaign.ROOT),
                    incumbent_confirmation=str(source), teaching_root=str(phase2_pilot.ROOT),
                    phase3_profile_root=str(PREVIOUS), a_after_issue_root=str(phase3_reprofile.TIMING),
                    dock_repair_root=str(phase3_e_recheck.DOCK_REPAIR),
                    previous_gate=storage.digest(PREVIOUS / "units/phase3-profile-gate/COMPLETED"),
                    previous_a=storage.digest(PREVIOUS / "units/phase3-a-informativeness/COMPLETED"),
                    cold_start_attempt=str(COLD_START),
                    cold_start_receipt=storage.digest(COLD_START / "units/a-repair-smoke/COMPLETED"),
                    model_sha256=storage.digest(model_path), initial=storage.digest(init / "COMPLETED"),
                    calibration=storage.digest(objective_path.parent / "COMPLETED"),
                    docking=storage.digest(phase3_e_recheck.DOCK_REPAIR / "units/e-dock-repair-verdict/COMPLETED"),
                    a_repair_variants=[dict(variant=i, backup=b, cadence=CADENCE) for i, b in enumerate(BACKUPS)],
                    owner=phase3_e_recheck.TUNE_OWNER, comparison_tag=TAG,
                    repair_hours=REPAIR_HOURS, screen_hours=phase3_screen.SCREEN_HOURS, phase4=False,
                    code={str(p.relative_to(campaign.PROJECT)): storage.digest(p) for p in sorted(set(files))})
    target = c.root / "repair-contract.json"
    if target.exists() and storage.read(target) != contract:
        raise RuntimeError("A repair code, recipe, or source changed; use a new version")
    if not target.exists():
        storage.write(target, contract)
    with (phase2_pilot.ROOT / "events.jsonl").open() as events:
        for row in map(json.loads, events):
            if row["type"] in ("readiness_point", "teaching_point"):
                c.events.emit(row["id"], row["type"], row["phase"],
                              **{k: v for k, v in row.items() if k not in ("id", "type", "phase", "time")})
    state = torch.load(init / "state.pt", weights_only=True, map_location="cpu")
    agents = Agents(c, state, prior, SettingsConfig(**settings),
                    torch.load(objective_path, weights_only=True, map_location="cpu"),
                    BayCalibration(**docking["calibration"]))
    return repair.load_model(model_path, c.device), agents, previous


def provenance(c, path):
    samples = policy = supervisor = 0
    for folder in sorted((c.root / "units").glob(path + "-*")):
        item = storage.sealed(c.root, folder.name, verify=True)
        if "agent" not in item:
            continue
        for row in item["rows"]:
            if not protocol.verify_trace(row):
                return False
            for tick in row["trace"]:
                if not tick["sampled"]:
                    continue
                expected = "supervisor" if tick["takeover"] else "policy_sample"
                residual = tick.get("issued_residual")
                if (not tick.get("latent_matched") or tick.get("latent_source") != expected
                        or residual is None or len(residual) != 7
                        or not torch.isfinite(torch.tensor(residual)).all()):
                    return False
                samples += 1
                supervisor += int(tick["takeover"])
                policy += int(not tick["takeover"])
    return samples > 0 and policy > 0 and supervisor > 0


def summarize(c, variant, row):
    value = row["outcomes"]["short"]
    start = storage.sealed(c.root, f"p3-{TAG}-A-v{variant}-start", verify=True)
    stats = value["stats"]
    return dict(variant=variant, backup=BACKUPS[variant], cadence=CADENCE,
                initial=value["initial_ball"], acquisition=value["ball_before"], retained=value["ball"],
                dock=value["dock"], generic_initial=protocol.rate(start, ("stop", "passage"), "common"),
                generic_after=value["old"], operational=phase3_screen.operational(row),
                provenance_ok=bool(stats["provenance_ok"] and provenance(c, f"p3-{TAG}-A-v{variant}")),
                fd_hits=stats["fd_fits"], ewc_hits=stats["ewc_fits"], seconds=row["cost"]["wall_s"])


def eligible(row):
    return bool(row["operational"] and row["provenance_ok"] and row["fd_hits"] and row["ewc_hits"]
                and row["retained"] > row["initial"])


@torch.no_grad()
def warmup(c, model, agents):
    """Pay CUDA/model startup before arming any command lease or using owner data."""
    started = time.perf_counter()
    picture = torch.zeros((1, 3, c.recipe.height, c.recipe.width), device=c.device)
    model.encoder(picture)
    model.actor(torch.zeros((1, model.actor[0].in_features), device=c.device))
    frame = Frame("stop", torch.zeros(2, 96), torch.tensor([[0., .3], [0., .3]]), 0., None, 0.)
    for variant in range(len(BACKUPS)):
        agent = agents.create("A", "startup", variant)
        before = agent.state_dict()
        agent.propose(frame, explore=False)
        if not phase3_screen.same(before, agent.state_dict()):
            raise RuntimeError("Startup inference changed persistent learner state")
    if c.device.type == "cuda":
        torch.cuda.synchronize(c.device)
    summary = dict(seconds=time.perf_counter() - started, acquired=0, optimizer_updates=0,
                   purpose="model/kernel initialization before robot arming; no owner observations")
    key = f"startup-warmup-{time.time_ns()}"
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", summary)
    print(f"Pre-arm startup: {summary['seconds']:.3f}s; no experience or updates.", flush=True)


def preflight(c, model, agents):
    key = "a-repair-smoke"
    kept = storage.sealed(c.root, key, verify=True)
    if kept is not None:
        if not kept["passed"]:
            raise campaign.Held("The repaired action/target acceptance did not pass")
        return
    c.operation_is("3A", "Exercise repaired actions, targets and independent restore", 2, rate_unit="conditions")
    training, _ = protocol.panel(c, "a-repair-smoke", mini=True)
    rows, snapshots = [], []
    for variant in range(len(BACKUPS)):
        agent = agents.create("A", "a-repair-smoke", variant)
        traces = []
        for task, n in (("stop", 12), ("dock", 8)):
            scene = training[task][0]
            row, _ = rollout(model, c.device, scene, phase3_e_recheck.TUNE_OWNER[task], agent,
                             c.seed(f"a-repair-smoke:{task}"), phase="dock" if task == "dock" else "teach",
                             limit=n, docking=task == "dock", teach=True, train=True, issue_first=True)
            traces.append(row)
            c.fresh_work += row["ticks"]
            c.guard()
        phase3_screen.assert_restore(agents, "A", "a-repair-smoke", variant, agent)
        stats = agent.stats()
        passed = bool(stats["provenance_ok"] and stats["fd_fits"] and stats["ewc_fits"]
                      and all(protocol.verify_trace(row) and row["p99_s"] < 1.
                              and not row["late"] and not row["lease_misses"] for row in traces))
        rows.append(dict(variant=variant, backup=BACKUPS[variant], passed=passed, stats=stats, rows=traces))
        snapshots.append(agent.state_dict())
        c.done = variant + 1
    with storage.unit(c.root, key) as pending:
        for i, state in enumerate(snapshots):
            torch.save(state, pending / f"state-{i}.pt")
        storage.write(pending / "summary.json", dict(passed=all(row["passed"] for row in rows), rows=rows))
    if not all(row["passed"] for row in rows):
        raise campaign.Held("The repaired action/target acceptance did not pass")


def comparison(c, model, agents):
    key = "a-repair-verdict"
    kept = storage.sealed(c.root, key, verify=True)
    if kept is not None:
        if not kept["passed"]:
            raise campaign.Held(kept["message"])
        return kept
    banks = protocol.panel(c, TAG)
    rows = []
    for variant in range(len(BACKUPS)):
        c.guard()
        row = phase3_screen.history(c, model, agents, arm="A", variant=variant, tag=TAG,
                                    owner=phase3_e_recheck.TUNE_OWNER, banks=banks)
        measured = summarize(c, variant, row)
        print(f"A repair: {measured}", flush=True)
        rows.append(measured)
        c.status(force=True)
    usable = [r for r in rows if eligible(r)]
    chosen = max(usable, key=lambda r: (r["retained"], r["dock"], -r["seconds"])) if usable else None
    message = (f"A action repair passed with {chosen['backup']} TD; beginning remaining tuning and screen."
               if chosen else "Neither repaired A backup improved retained success while passing timing, "
               "action provenance, FD and EWC checks. The six-block screen was not started.")
    result = dict(passed=chosen is not None, selected_variant=chosen["variant"] if chosen else None,
                  rows=rows, message=message)
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", result)
    c.events.emit(key, "gate", "3A", message=message)
    print(message, flush=True)
    if chosen is None:
        raise campaign.Held(message)
    return result


def admission(c, previous, verdict, preceding):
    key = "phase3-profile-gate"
    kept = storage.sealed(c.root, key, verify=True)
    if kept is not None:
        if not kept["passed"]:
            raise campaign.Held(kept["message"])
        return kept
    selected = verdict["selected_variant"]
    a = storage.sealed(c.root, f"p3-{TAG}-A-v{selected}-result", verify=True)
    others = sum(previous["methods"][arm]["cost"]["wall_s"] for arm in protocol.METHODS[1:])
    # Two configurations per remaining method, then six paired blocks with
    # a full-budget A fork. Include evaluation and 30% timing headroom.
    remaining = 1.3 * (2 * others + 6 * (1.6 * a["cost"]["wall_s"] + others)) / 3600
    spent = c.past_hours + (time.monotonic() - c.start) / 3600 - preceding
    forecast = spent + remaining
    free = phase3_screen.storage_free(c.root)
    reasons = []
    if forecast > phase3_screen.SCREEN_HOURS:
        reasons.append("projected total exceeds the existing 24-hour Phase 3 cap")
    if free < c.recipe.min_free_gib + 10:
        reasons.append("insufficient SSD headroom")
    message = (f"Repaired A admitted; forecast {remaining:.2f} more active hours for remaining tuning and screen."
               if not reasons else "Screen held: " + "; ".join(reasons))
    result = {**previous, "passed": not reasons, "message": message,
              "methods": {**previous["methods"], "A": a},
              "variants": {**previous["variants"], "A": selected}, "a_backup": BACKUPS[selected],
              "forecast_hours": forecast, "remaining_hours": remaining, "spent_hours": spent,
              "free_gib": free, "reuse": ["B", "C", "D", "E"]}
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", result)
    c.events.emit(key, "gate", "3A", message=message)
    print(message, flush=True)
    if reasons:
        raise campaign.Held(message)
    return result


def execute(c, preceding, start):
    if storage.sealed(c.root, "a-repair-verdict", verify=True) is None:
        c.recipe = replace(c.recipe, stage_hours=min(c.recipe.stage_hours, start + REPAIR_HOURS))
    c.operation_is("3A", "Verify A action-repair prerequisites", 1)
    model, agents, previous = inputs(c)
    warmup(c, model, agents)
    preflight(c, model, agents)
    verdict = comparison(c, model, agents)
    gate = admission(c, previous, verdict, preceding)
    return phase3_screen.screen(c, model, agents, preceding, gate, require_a_lift=True,
                                tune_owner=phase3_e_recheck.TUNE_OWNER, fixed_a=verdict["selected_variant"])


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
            cli.error("No A repair to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    sources = (PREVIOUS, COLD_START, phase3_e_recheck.DOCK_REPAIR, phase3_reprofile.PREVIOUS,
               phase3_screen.EXPLORATION_SOURCE, phase2_pilot.ROOT, incumbent_confirmation.ROOT, campaign.ROOT)
    if any(root == source or source in root.parents for source in sources):
        cli.error("Use a separate output root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        cli.error("The authorized GPU experiment requires CUDA")
    predecessor = storage.read(PREVIOUS / "status.json")
    cold_start = storage.read(COLD_START / "status.json")
    preceding = storage.read(phase2_pilot.ROOT / "status.json")["elapsed_hours"]
    if predecessor["state"] != "held" or cold_start["state"] != "held":
        cli.error("The preceding A comparison and cold-start acceptance must be held")
    with storage.locked(root):
        started = (root / "status.json").exists()
        if started and storage.read(root / "status.json")["state"] == "completed":
            cli.error("The Phase 3 screen already completed")
        recipe = replace(campaign.Recipe(), stage_hours=preceding + phase3_screen.SCREEN_HOURS)
        c = campaign.Campaign(root, long_fit.NOTE, recipe, torch.device("cuda"), args.resume)
        if not started:
            c.past_hours = cold_start["elapsed_hours"]
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        try:
            message = execute(c, preceding, predecessor["elapsed_hours"])
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except Exception as error:
            kind = "held" if isinstance(error, campaign.Held) else "error"
            if kind == "error":
                traceback.print_exc()
            c.events.emit(f"a-repair:{time.time_ns()}", "warning", c.phase, severity=kind,
                          message=str(error), needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if kind == "error":
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
