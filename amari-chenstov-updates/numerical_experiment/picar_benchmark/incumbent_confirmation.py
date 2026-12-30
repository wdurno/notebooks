"""Fresh held-out critic confirmation and the unchanged Plan 24 readiness gates."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import (campaign, critic_support_audit as audit, generic, incumbent, incumbent_init,
               long_fit, readiness, repair, storage, teacher, teaching_pilot, timing_campaign,
               timing_runtime)


ROOT = teaching_pilot.ROOT.with_name("foundation-incumbent-confirmation-v1")
PANEL = "incumbent-fresh-returns-v1"
LAYOUTS_PER_TASK = 16


def close_tail(row, reward, duration):
    """Account for a terminal delivery lag under the previous, still-active action."""
    if row["discount"] <= 0 or duration <= 0:
        raise ValueError("A terminal tail requires an open transition and elapsed time")
    row["reward"] += row["discount"] * reward
    row["elapsed"] += duration
    row["discount"] = 0.


def label_returns(rows):
    if not rows or rows[-1]["discount"] != 0 or any(r["discount"] <= 0 for r in rows[:-1]):
        raise ValueError("A held-out return requires a complete episode")
    value = 0.
    for row in reversed(rows):
        value = row["reward"] + row["discount"] * value
        row["return"] = value


def collect_episode(model, device, scene, choice, profile, rng):
    def progress(before, after):
        seconds = after.physical_time_s - before.physical_time_s
        return .10 * (incumbent.public_potential(after) - incumbent.public_potential(before)) - .002 * seconds

    rows, tail_seconds = [], 0.
    context = generic.StudentContext(model, device)
    with teacher.environment(scene.task, scene) as env:
        obs = env.reset(seed=scene.seed)
        schedule = timing_runtime.Schedule(env)
        context.observe(obs)
        while not timing_runtime.terminal(env.measurements()) and schedule.armed:
            feature, command = context.predict(choice)
            next_obs = schedule.frame(obs, command, timing_runtime.delay_ticks(
                profile, len(rows), rng, schedule.dt))
            measured = env.measurements()
            terminal = timing_runtime.terminal(measured)
            issued = schedule.last is not None and schedule.last[1].observation_id == obs.observation_id
            after = env.observe() if next_obs is None else next_obs
            seconds = after.physical_time_s - obs.physical_time_s
            if not issued:
                if terminal and rows:
                    if seconds > 0:
                        close_tail(rows[-1], progress(obs, after), seconds)
                        context.observe(after)
                        rows[-1]["next_feature"] = context.predict(choice)[0].cpu()
                        tail_seconds = seconds
                    else:
                        rows[-1]["discount"] = 0.
                break
            if seconds <= 0:
                break
            context.observe(after)
            next_feature, _ = context.predict(choice)
            rows.append(dict(feature=feature.cpu(), action=torch.zeros(7), next_feature=next_feature.cpu(),
                             reward=progress(obs, after), discount=0. if terminal else .98**seconds,
                             elapsed=seconds))
            if next_obs is None:
                break
            obs = next_obs
        outcome = teacher.common_outcome(env.measurements()).reason
        if schedule.lease_misses:
            outcome = "lease_expired"
    complete = bool(rows and rows[-1]["discount"] == 0 and outcome in ("complete", "contact", "deadline"))
    if complete:
        label_returns(rows)
    return (rows if complete else []), dict(outcome=outcome, accepted=complete,
                                            acquired=len(rows), terminal_tail_s=tail_seconds)


def collect_validation(c, model, used_seeds):
    c.operation_is("1", "Collect fresh held-out critic episodes", 4 * LAYOUTS_PER_TASK, rate_unit="episodes")
    rows, report = [], []
    seeds = set(used_seeds)
    for task, choices in teacher.CONVENTIONS.items():
        for i in range(LAYOUTS_PER_TASK):
            scene = timing_campaign.layout_record(c, PANEL, task, i, qualification=False)
            if scene.seed in seeds:
                raise RuntimeError("Held-out layout seed reused")
            seeds.add(scene.seed)
            profile = timing_runtime.PROFILES[(i // 4) % 2]
            for choice in choices:
                c.guard()
                key = f"fresh-return-{task}-{i:02d}-{choice}"
                directory = c.root / "units" / key
                entry = storage.sealed(c.root, key, verify=True)
                if entry is None:
                    episodes, info = collect_episode(model, c.device, scene, choice, profile,
                        np.random.default_rng(c.seed(f"{PANEL}:{task}:{scene.seed}:{choice}")))
                    entry = dict(**info, seed=scene.seed, task=task, choice=choice, profile=profile,
                                 n=len(episodes))
                    with storage.unit(c.root, key) as pending:
                        torch.save(episodes, pending / "records.pt")
                        storage.write(pending / "summary.json", entry)
                    c.fresh_work += 1
                if entry["seed"] != scene.seed or entry["choice"] != choice or entry["profile"] != profile:
                    raise RuntimeError("Held-out episode identity changed")
                row = torch.load(directory / "records.pt", weights_only=True, map_location="cpu")
                if entry["n"] != len(row):
                    raise RuntimeError("Held-out transition count differs")
                rows.extend(row)
                report.append(entry)
                c.done = len(report)
    metrics = dict(episodes=len(report), complete=sum(r["accepted"] for r in report),
                   transitions=len(rows), endings=dict(Counter(r["outcome"] for r in report)),
                   tails=sum(r["terminal_tail_s"] > 0 for r in report))
    print(f"Fresh held-out panel: {metrics}", flush=True)
    if len(rows) < 448 or any(not r["accepted"] for r in report):
        raise campaign.Held("Fresh critic panel did not produce the required complete episode returns")
    return rows, metrics


def execute(c):
    source = teaching_pilot.ROOT
    prior = storage.sealed(source, "initialized-critics", verify=True)
    generic_pass = storage.sealed(readiness.ROOT, "generic-qualified", verify=True)
    qualified = storage.sealed(timing_campaign.ROOT, "timing-qualified", verify=True)
    if prior is None or generic_pass is None or qualified is None:
        raise campaign.Held("Missing sealed prerequisite for the incumbent confirmation")
    if prior["after_mse"] <= 1.20 * prior["before_mse"]:
        raise RuntimeError("Expected the stopped incumbent fit")
    model_path = Path(qualified["selected"])
    if storage.digest(model_path) != qualified["sha256"]:
        raise RuntimeError("Qualified policy changed")
    c.operation_is("1", "Verify the original critic inputs", 1)
    train, receipts, _ = audit.read_rows(source, "train", prior["train"])
    _, previous_holdout, _ = audit.read_rows(source, "validation", prior["validation"])
    panel = storage.sealed(readiness.ROOT, "bank-generic-qualification", verify=True)
    old_scenes = {storage.read(source / "units" / name / "summary.json")["seed"]
                  for name, _ in receipts + previous_holdout}
    old_scenes.update(row["seed"] for row in panel["accepted"])
    files = (Path(__file__), Path(incumbent.__file__), Path(incumbent_init.__file__),
             Path(audit.__file__), Path(teaching_pilot.__file__), Path(timing_campaign.__file__),
             Path(timing_runtime.__file__), Path(generic.__file__), Path(readiness.__file__),
             Path(repair.__file__), campaign.PROJECT / "numerical_experiment/picar_stm_shape/learner.py",
             campaign.PROJECT / "numerical_experiment/picar_head_awac/learner.py",
             campaign.PROJECT / "numerical_experiment/picar_head_awac/likelihood.py",
             campaign.PROJECT / "numerical_experiment/picar_alignment_coverage/archive.py")
    contract = dict(schema=1, source=str(source), source_config=storage.digest(source / "config.json"),
                    train=[list(item) for item in receipts], previous_holdout=[list(item) for item in previous_holdout],
                    model_sha256=qualified["sha256"], panel=PANEL, layouts_per_task=LAYOUTS_PER_TASK,
                    stage="confirmation only", code={str(p): storage.digest(p) for p in files},
                    generic_panel=storage.digest(readiness.ROOT / "units/bank-generic-qualification/COMPLETED"))
    path = c.root / "confirmation-contract.json"
    if path.exists() and storage.read(path) != contract:
        raise RuntimeError("Confirmation source or design changed; a new run is required")
    if not path.exists():
        storage.write(path, contract)
    with (readiness.ROOT / "events.jsonl").open() as file:
        for row in map(json.loads, file):
            if row["type"] == "readiness_point":
                c.events.emit(row["id"], row["type"], row["phase"],
                              **{k: v for k, v in row.items() if k not in ("id", "type", "phase", "time")})
    model = repair.load_model(model_path, c.device)
    valid, held_out = collect_validation(c, model, old_scenes)
    seed = c.seed("incumbent:init")
    learner = incumbent.create(seed, c.device)
    critic = audit.ZeroResidualLearner(learner.heads, learner.recipe, seed, learner.method)
    fitted = incumbent_init.fit(c, critic, train, valid, smoke=False)
    with_gate = dict(**fitted, **held_out, passed=fitted["after_mse"] <= 1.20 * fitted["before_mse"])
    if storage.sealed(c.root, "fresh-critic-gate", verify=True) is None:
        with storage.unit(c.root, "fresh-critic-gate") as pending:
            storage.write(pending / "summary.json", with_gate)
    c.events.emit("fresh-critic-gate", "gate", "1", message=(
        f"Fresh critic gate {'passed' if with_gate['passed'] else 'not met'}: "
        f"held-out return MSE {fitted['before_mse']:.6g} to {fitted['after_mse']:.6g}."))
    if not with_gate["passed"]:
        raise campaign.Held("Corrected critic degraded fresh held-out observed-return error by more than 20%")

    # Use the original learner and Fisher design after the supported warm-start fit.
    learner.load_state_dict(critic.state_dict())
    report = incumbent_init.archive(c, learner, train, valid)
    clone = incumbent_init.restore(c)
    c.events.emit("incumbent-numerics", "gate", "1",
                  message=f"Restored Fisher trace {report['fisher_trace']:.4g}; "
                          f"EWC displacement penalty {report['probe_penalty']:.4g}.")

    def factory(route):
        context = generic.StudentContext(model, c.device)
        selected = None

        def policy(obs, cue):
            nonlocal selected
            if cue != generic.CUE:
                raise ValueError("Incumbent readiness expects the ordinary cue")
            if selected is None:
                selected = route(obs)
            context.observe(obs)
            features, base = context.predict(selected)
            return incumbent.control_from_residual(base, clone.choose(features, explore=False))
        return policy

    results = readiness.evaluate(c, model, [teacher.Layout(**row) for row in panel["accepted"]],
                                 "restored-incumbent", factory=factory)
    if not readiness.passed(results):
        raise campaign.Held("Restored incumbent did not retain generic cue competence")
    if storage.sealed(c.root, "incumbent-ready", verify=True) is None:
        with storage.unit(c.root, "incumbent-ready") as pending:
            storage.write(pending / "summary.json", dict(results=results, numerics=report, critic=with_gate,
                          model=str(model_path), model_sha256=qualified["sha256"],
                          record_semantics="causal RGB progress proxy, zero-residual TD warm start"))
    return "Corrected critic, initial Fisher and restored policy qualified. Phase 2 not dispatched."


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
            cli.error("No confirmation run to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    if any(root == prior or prior in root.parents for prior in (teaching_pilot.ROOT, readiness.ROOT, timing_campaign.ROOT)):
        cli.error("Use a new root, not a source run")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    preceding = storage.read(teaching_pilot.ROOT / "status.json")["elapsed_hours"]
    with storage.locked(root):
        started = (root / "status.json").exists()
        if started and storage.read(root / "status.json")["state"] == "completed":
            cli.error("Readiness confirmation already complete")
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
            c.events.emit(f"{kind}:{time.time_ns()}", "warning", "1", severity="hold" if kind == "held" else "error",
                          message=str(error), needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if kind == "error":
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
