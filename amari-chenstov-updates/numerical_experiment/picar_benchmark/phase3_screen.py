"""Plan 24 Phase 3: bounded engineering profile, tuning, then six paired blocks."""

from argparse import ArgumentParser
import copy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import campaign, incumbent_confirmation, long_fit, phase2_pilot, phase3_protocol as protocol
from . import phase3_calibration, repair, storage, teaching
from .phase3_corrections import Corrections, Settings
from .phase3_incumbent import Incumbent
from .phase3_objective import Objective, build_policy
from .phase3_rlpd import RLPD
from .phase3_types import Frame


EXPLORATION_SOURCE = phase2_pilot.ROOT.with_name("phase3-screen-v1")
ROOT = phase2_pilot.ROOT.with_name("phase3-screen-v2")
PROFILE_HOURS = 3.
SCREEN_HOURS = 24.
VARIANTS = {"A": ({}, {"update_every": 4}), "B": ({}, {"lr": .12}),
            "C": ({}, {"update_every": 2}), "D": ({}, {"strength": 2.}),
            "E": ({}, {"min_votes": 1})}


def verify(c):
    gate = storage.sealed(phase2_pilot.ROOT, "teaching-pilot", verify=True)
    if gate is None or not gate["success_gate"]:
        raise campaign.Held("The bounded Phase 2 teaching gate has not passed")
    source = incumbent_confirmation.ROOT
    model_path = phase2_pilot.qualified_model(source)
    files = sorted(Path(__file__).parent.glob("phase3_*.py"))
    run_contract = dict(schema=1, parent=str(campaign.ROOT), incumbent_confirmation=str(source),
                        teaching_root=str(phase2_pilot.ROOT), model_sha256=storage.digest(model_path),
                        checkpoint=storage.digest(source / "units/incumbent-initialized/COMPLETED"),
                        pilot=storage.digest(phase2_pilot.ROOT / "units/teaching-pilot/COMPLETED"),
                        settings_calibration="clean owner-independent frozen-policy stops, not replay",
                        exploratory_source=str(EXPLORATION_SOURCE),
                        exploratory_contract=storage.digest(EXPLORATION_SOURCE / "repair-contract.json"),
                        exploratory_bank=storage.digest(EXPLORATION_SOURCE / "units" /
                                                        "bank-p3-owner-independent-prior/COMPLETED"),
                        code={p.name: storage.digest(p) for p in files}, variants={k: list(v) for k, v in VARIANTS.items()},
                        budgets=dict(short=protocol.SHORT, full=protocol.FULL, docking=protocol.DOCK),
                        blocks=6, phase4=False, profile_hours=PROFILE_HOURS, screen_hours=SCREEN_HOURS)
    contract = c.root / "repair-contract.json"
    if contract.exists() and storage.read(contract) != run_contract:
        raise RuntimeError("Phase 3 inputs, code, or budgets changed; use a new version")
    if not contract.exists():
        storage.write(contract, run_contract)
    with (phase2_pilot.ROOT / "events.jsonl").open() as source_events:
        for row in map(json.loads, source_events):
            if row["type"] in ("readiness_point", "teaching_point"):
                c.events.emit(row["id"], row["type"], row["phase"],
                              **{k: v for k, v in row.items() if k not in ("id", "type", "phase", "time")})
    return model_path, torch.load(source / "units/incumbent-initialized/state.pt", weights_only=True,
                                  map_location="cpu")


class Agents:
    def __init__(self, c, state, prior, settings, clean_evidence, exploration_receipt):
        self.c, self.state, self.prior = c, state, prior
        self.settings = settings
        cached = storage.sealed(c.root, "owner-independent-calibration", verify=True)
        if cached is None:
            self.objective = build_policy(prior)
            with storage.unit(c.root, "owner-independent-calibration") as pending:
                torch.save(self.objective, pending / "objective.pt")
                storage.write(pending / "summary.json", dict(physical_prior=len(prior),
                              settings=asdict(self.settings), objective="trained frozen primitive combiner",
                              clean_stops=clean_evidence, exploratory=exploration_receipt))
        else:
            if (cached["exploratory"] != exploration_receipt or cached["clean_stops"] != clean_evidence
                    or cached["settings"] != {**asdict(settings), "far_span": list(settings.far_span),
                                              "near_span": list(settings.near_span)}):
                raise RuntimeError("Phase 3 calibration inputs changed")
            self.objective = torch.load(c.root / "units/owner-independent-calibration/objective.pt",
                                        weights_only=True, map_location="cpu")

    def create(self, arm, tag, variant=0):
        device, seed = self.c.device, self.c.seed(f"p3:learner:{tag}:{arm}")
        kwargs = VARIANTS[arm][variant]
        if arm == "A":
            return Incumbent(device, seed, self.state, **kwargs)
        if arm == "B":
            return Corrections(device, seed, self.prior, **kwargs)
        if arm == "C":
            return RLPD(device, seed, self.prior, **kwargs)
        if arm == "D":
            return Objective(device, seed, policy=self.objective, **kwargs)
        return Settings(device, seed, config=replace(self.settings, **kwargs))


def same(left, right):
    if torch.is_tensor(left):
        return torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(x, y) for x, y in zip(left, right, strict=True))
    return left == right


def assert_restore(agents, arm, tag, variant, agent):
    state = copy.deepcopy(agent.state_dict())
    clone = agents.create(arm, tag, variant)
    clone.load_state_dict(state)
    feature = torch.zeros(2, 96)
    frame = Frame("stop", feature, torch.tensor([[0., .3], [0., 0.]]), .1, None, 2.)
    if not same(state, clone.state_dict()) or not torch.equal(agent.act(frame, explore=False),
                                                             clone.act(frame, explore=False)):
        raise RuntimeError(f"{arm} did not reproduce an independent checkpoint restore")
    return clone


def history(c, model, agents, *, arm, variant, tag, owner, banks, long=False, short_ticks=protocol.SHORT,
            dock_ticks=protocol.DOCK):
    path = f"p3-{tag}-{arm}-v{variant}"
    key = path + "-result"
    sealed = storage.sealed(c.root, key, verify=True)
    if sealed is not None:
        return sealed
    started = time.perf_counter()
    training, test = banks
    agent = agents.create(arm, tag, variant)
    phases, outcomes, evals = [], {}, []
    issue_first = arm == "A" and getattr(agents, "issue_first", False)

    def test_at(stage, learner, *, tasks=("stop", "passage", "dock"), old=False):
        state = copy.deepcopy(learner.state_dict())
        measure = protocol.assess(c, model, learner, key=f"{path}-{stage}", tag=tag,
                                  test=test, owner=owner, tasks=tasks,
                                  choice_override={k: v[0] for k, v in teaching.OPTIONS.items()} if old else None)
        if not same(state, learner.state_dict()) or any(r["monitored_s"] for r in measure["rows"]):
            raise RuntimeError(f"{arm} evaluation changed persistent state or used owner assistance")
        evals.append(measure)
        return measure

    def train_at(stage, learner, ticks, *, suffix="", offset=0):
        before = learner.stats() if issue_first else None
        row = protocol.train(c, model, learner, tag=tag, path=path + suffix, stage=stage,
                             training=training, owner=owner, total=ticks, offset=offset, issue_first=issue_first)
        if before is not None:
            after = learner.stats()
            cadence = learner.update_every
            recipe = learner.learner.recipe
            fits_due = recipe.rounds * (after["acquired"] // cadence - before["acquired"] // cadence)
            if (after["acquired"] - before["acquired"] != row["learned"]
                    or after["fits"] - before["fits"] != fits_due
                    or after["retired"] != max(0, after["acquired"] - recipe.capacity)):
                raise RuntimeError("Incumbent post-delivery replay, update, or retirement accounting failed")
        row["phase"] = stage
        phases.append(row)
        return row

    def branch(label, learner):
        pre = test_at(f"{label}-before", learner)
        old_pre = test_at(f"{label}-old-before", learner, tasks=("stop", "passage"), old=True)
        train_at("dock", learner, dock_ticks, suffix=f"-{label}")
        post = test_at(f"{label}-after", learner)
        old_post = test_at(f"{label}-old-after", learner, tasks=("stop", "passage"), old=True)
        metrics = protocol.private_metrics(pre, post, old_pre, old_post)
        metrics["stats"] = learner.stats()
        outcomes[label] = metrics

    start = test_at("start", agent)
    first = train_at("teach", agent, short_ticks)
    if first["attention"] > 480:
        raise RuntimeError("Personalization attention exceeded 480 seconds")
    fork_state = copy.deepcopy(agent.state_dict())
    branch("short", assert_restore(agents, arm, tag, variant, agent))
    if not same(fork_state, agent.state_dict()):
        raise RuntimeError("Short branch altered the long continuation state")
    if long:
        extra = train_at("continue", agent, protocol.FULL - protocol.SHORT, offset=protocol.SHORT)
        if extra["attention"]:
            raise RuntimeError("The long-only continuation used extra owner feedback")
        branch("long", agent)
    if any(row["attention"] > 120 for row in phases if row["phase"] == "dock"):
        raise RuntimeError("Dock attention exceeded 120 seconds")
    cost = protocol.rollup_evals(*evals)
    stages = phases + [cost]
    acquired = sum(row["ticks"] for row in phases)
    clocks = [v for row in stages for v in row["clocks"]]
    totals = {k: sum(row[k] for row in stages) for k in ("ticks", "learned", "late", "expiry", "invalid", "delivered")}
    records = [folder for folder in (c.root / "units").glob(f"{path}-*") if folder.is_dir()]
    # Every sampled training transition is checked against its actual receipt.
    # Evaluation receipts need the same validation and may not be training rows.
    for folder in records:
        unit = storage.sealed(c.root, folder.name)
        if any(not protocol.verify_trace(row) for row in unit.get("rows", ())):
            raise RuntimeError(f"Invalid action or attention provenance in {folder.name}")
    totals.update(p99_s=float(np.quantile(clocks, .99)), acquired=acquired,
                  eval_ticks=cost["ticks"], attention=sum(p["attention"] for p in phases),
                  wall_s=sum(p["wall_s"] for p in stages),
                  session_wall_s=time.perf_counter() - started)
    if getattr(agents, "issue_first", False):
        def timing(intervals):
            return {**{k: sum(r[k] for r in intervals) for k in ("late", "expiry", "invalid", "ticks")},
                    "p99_s": float(np.quantile([v for r in intervals for v in r["clocks"]], .99))}
        totals.update(training_runtime=timing(phases), evaluation_runtime=timing([cost]), issue_first=issue_first)
    for values in outcomes.values():
        values["initial_ball"] = protocol.rate(start, ("stop", "passage"))
    sealed = dict(method=arm, variant=variant, owner=owner, outcomes=outcomes, cost=totals,
                  privacy="receipt proof plus fixed public input; frozen endpoints enforced")
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", sealed)
    print(f"{tag} {arm}/{variant}: retained {outcomes['short']['ball']:.1%}, {acquired:,} fresh ticks; "
          f"service p99 {totals['p99_s']:.3f}s, {totals['late']} late", flush=True)
    return sealed


def schedule(c, tag, methods):
    out = list(methods)
    np.random.default_rng(c.seed(f"p3:order:{tag}")).shuffle(out)
    return out


def block(c, model, agents, *, bank, index, variants, methods=protocol.METHODS, long=False, mini=False,
          owner=None):
    tag = f"{bank}-{index:02d}"
    c.operation_is("3A" if bank.startswith("profile") else "3", f"Paired block {tag}", len(methods), rate_unit="arms")
    banks = protocol.panel(c, tag, mini=mini)
    owner = protocol.owner_for(c, bank, index) if owner is None else owner
    rows = {}
    for arm in schedule(c, tag, methods):
        c.guard()
        rows[arm] = history(c, model, agents, arm=arm, variant=variants[arm], tag=tag, owner=owner, banks=banks,
                            long=long and arm == "A", short_ticks=30 if mini else protocol.SHORT,
                            dock_ticks=30 if mini else protocol.DOCK)
    return rows


def operational(row):
    cost = row["cost"]
    measurements = (cost["training_runtime"], cost["evaluation_runtime"]) if "training_runtime" in cost else (cost,)
    return all(not m["invalid"] and m["p99_s"] < 1.
               and max(m["late"], m["expiry"]) <= .01 * m["ticks"] for m in measurements)


def pilot_evidence(row):
    val = row["outcomes"]["short"]
    return (val["ball_before"] - val["initial_ball"] >= .15 and val["ball"] >= .5
            and val["dock"] >= .70 and val["dock"] - val["dock_before"] >= .15
            and val["ball_before"] - val["ball"] <= .05)


def settings_direction(row, sign):
    votes = row["outcomes"]["short"]["stats"]["votes_by_task"]
    minimum = 1 if row["variant"] else 2
    return all(sign * votes[task] >= minimum for task in teaching.OPTIONS)


def profile(c, model, agents, preceding, *, bank="profile", initial_variants=None,
            attempt_repair=True, a_default_seconds=None):
    key = "phase3-profile-gate"
    kept = storage.sealed(c.root, key, verify=True)
    if kept is not None:
        if not kept["passed"]:
            raise campaign.Held(kept["message"])
        return kept
    variants = dict.fromkeys(protocol.METHODS, 0) if initial_variants is None else dict(initial_variants)
    # A cold smoke validates the real learner, simulator, and disk restore
    # path without spending a full paired block on a software defect.
    block(c, model, agents, bank=bank + "-smoke", index=0, variants=variants, mini=True)
    profile_owner = dict(zip(teaching.OPTIONS, ("far", "right", "far"), strict=True))
    started = time.perf_counter()
    rows = block(c, model, agents, bank=bank, index=0, variants=variants, long=True, owner=profile_owner)
    failures = [arm for arm, row in rows.items() if not operational(row)]
    e_pass = pilot_evidence(rows["E"]) and settings_direction(rows["E"], 1)
    elapsed_block = max(time.perf_counter()-started, sum(r["cost"]["wall_s"] for r in rows.values()))
    accepted = 0
    if attempt_repair and (failures or not e_pass):
        # Bounded predeclared resource/observability repair, assessed on a
        # different set of layouts. The proposer cannot change either gate.
        for arm in failures:
            if arm in ("A", "C"):
                variants[arm] = 1
        if not e_pass:
            variants["E"] = 1
        if any(variants.values()) and not any(arm not in ("A", "C") for arm in failures):
            c.events.emit("profile-repair", "warning", "3A", severity="info",
                          message="Trying the predeclared cadence or E evidence alternative on a new profile block.")
            started = time.perf_counter()
            rows = block(c, model, agents, bank=bank + "-repair", index=0, variants=variants, long=True,
                         owner=profile_owner)
            elapsed_block = max(time.perf_counter()-started, sum(r["cost"]["wall_s"] for r in rows.values()))
            failures = [arm for arm, row in rows.items() if not operational(row)]
            e_pass = pilot_evidence(rows["E"]) and settings_direction(rows["E"], 1)
            accepted = 1
    opposite = None
    if not failures and e_pass:
        # Check E on opposing feedback from an identical foundation clone;
        # use a separate profile-only layout family, not a screening block.
        opposite_owner = dict(zip(teaching.OPTIONS, ("near", "left", "near"), strict=True))
        opposite = block(c, model, agents, bank=bank + "-opposite", index=0, variants=variants,
                         methods=("E",), owner=opposite_owner)["E"]
        val = opposite["outcomes"]["short"]
        e_pass = operational(opposite) and settings_direction(opposite, -1) and val["ball"] >= .70 and val["dock"] >= .70

    # Six complete screens and two five-arm short tuning panels. The factor
    # covers reports/dispatch and variation beyond the measured profile.
    spent = c.past_hours + (time.monotonic() - c.start)/3600 - preceding
    # Tuning may select the original one-update-per-interval cadence. Do
    # not forecast all future A runs at the cheaper profiling cadence.
    cadence_reserve = 0. if a_default_seconds is None else max(0., a_default_seconds - rows["A"]["cost"]["wall_s"])
    predicted = spent + 1.3 * 8 * (elapsed_block + cadence_reserve) / 3600
    bytes_now = sum(p.stat().st_size for p in c.root.rglob("*") if p.is_file())
    free = storage_free(c.root)
    reserve = 75. + 10 * bytes_now / campaign.GIB
    a = rows["A"]["outcomes"]["long"]["stats"]
    a_exercised = bool(a["retired"] and a["fd_fits"] and a["ewc_fits"])
    reasons = []
    if failures:
        reasons.append("latency/receipt gate failed: " + ", ".join(failures))
    if not e_pass:
        reasons.append("simple settings did not pass the matched teaching and docking checks")
    if not a_exercised:
        reasons.append("incumbent FD or EWC did not exercise on the live profile")
    if predicted > SCREEN_HOURS:
        reasons.append(f"projected {predicted:.1f} h exceeds the authorized range")
    if free < reserve:
        reasons.append("projected peak staging would leave under 75 GiB free")
    diagnostics = dict(passed=not reasons, profile_attempt=accepted, spent_hours=spent,
                       forecast_hours=predicted, free_gib=free, projected_peak_reserve_gib=reserve,
                       profile_block_seconds=elapsed_block, variants=variants, methods=rows, opposite_e=opposite,
                       a_cadence_reserve_seconds=cadence_reserve,
                       message="Phase 3A passed; proceeding to development tuning." if not reasons
                       else "Phase 3A held: " + "; ".join(reasons) + ".")
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", diagnostics)
    c.events.emit(key, "phase3_gate", "3A", passed=not reasons, message=diagnostics["message"],
                  forecast_hours=predicted, profile_block_seconds=elapsed_block)
    c.events.emit(key + "-verdict", "gate", "3A", message=diagnostics["message"])
    print(f"{diagnostics['message']} Forecast {predicted:.2f} active hours.", flush=True)
    if reasons:
        raise campaign.Held(diagnostics["message"])
    return diagnostics


def storage_free(root):
    info = os.statvfs(root)
    return info.f_bavail * info.f_frsize / campaign.GIB


def tuning_candidate(values, *, require_lift=False):
    use = [v for v in values if v["operational"] and (not require_lift or v["retained"] > v["initial"])]
    return max(use, key=lambda v: (v["retained"], v["dock"], -v["seconds"])) if use else None


def tune(c, model, agents, profile_gate, *, require_a_lift=False, tune_owner=None, fixed_a=None):
    key = "phase3-locked-nominees"
    locked = storage.sealed(c.root, key, verify=True)
    if locked is not None:
        if fixed_a is not None and locked["variants"]["A"] != fixed_a:
            raise RuntimeError("The locked A nominee differs from its repair gate")
        return locked["variants"]
    defaults = profile_gate["variants"]
    # Match both variants on the same wholly separate development bank.
    tag = "tune-00"
    banks = protocol.panel(c, tag)
    owner = protocol.owner_for(c, "tune", 0) if tune_owner is None else tune_owner
    search, selected = {}, {}
    order = schedule(c, tag, protocol.METHODS)
    if require_a_lift:
        order = ["A", *(arm for arm in order if arm != "A")]
    for arm in order:
        values = []
        for variant in (defaults[arm], 1 - defaults[arm]):
            c.guard()
            row = history(c, model, agents, arm=arm, variant=variant, tag=tag, owner=owner, banks=banks)
            val = row["outcomes"]["short"]
            values.append(dict(variant=variant, retained=val["ball"], initial=val["initial_ball"], dock=val["dock"],
                               operational=operational(row), seconds=row["cost"]["wall_s"]))
        best = tuning_candidate(values, require_lift=require_a_lift and arm == "A")
        if arm == "A" and fixed_a is not None:
            candidates = [v for v in values if v["variant"] == fixed_a]
            best = tuning_candidate(candidates, require_lift=require_a_lift)
        if require_a_lift and arm == "A":
            evidence = dict(passed=best is not None, rows=values, owner=owner)
            a_key = "phase3-a-informativeness"
            a_gate = storage.sealed(c.root, a_key, verify=True)
            if a_gate is None:
                with storage.unit(c.root, a_key) as pending:
                    storage.write(pending / "summary.json", evidence)
            elif a_gate != evidence:
                raise RuntimeError("The sealed A tuning gate differs from its measured histories")
            print(f"A tuning informativeness: {evidence}", flush=True)
            if best is None:
                raise campaign.Held("Neither A cadence improved retained success over its unpersonalized start "
                                    "and passed timing on the tuning block. The six-block screen was not started.")
            c.events.emit(a_key, "gate", "3", message="A learned above its unpersonalized start during tuning.")
        if best is None:
            raise campaign.Held(f"No operational tuning configuration for {arm}")
        search[arm], selected[arm] = values, best["variant"]
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", dict(variants=selected, search=search))
    c.events.emit(key, "gate", "3", message="All five methods locked before the independent screen.")
    return selected


def screen_metrics(blocks):
    table = {}
    for arm in protocol.METHODS:
        records = [block[arm] for block in blocks]
        v = [r["outcomes"]["short"] for r in records]
        mean = {key: float(np.mean([r[key] for r in v])) for key in v[0] if key != "stats"}
        mean.update(service_p99=max(r["cost"]["p99_s"] for r in records),
                    trained_ticks=sum(r["cost"]["acquired"] for r in records),
                    operational=all(operational(r) for r in records))
        mean["eligible"] = bool(mean["operational"] and mean["ball"] >= .80 and mean["dock"] >= .70
                                and mean["dock"] - mean["dock_before"] >= .15
                                and mean["old_before"] - mean["old"] <= .05 and mean["contacts"] <= .05)
        table[arm] = mean
    long = [row["A"]["outcomes"]["long"] for row in blocks]
    reference = dict(retained=float(np.mean([r["ball"] for r in long])),
                     initial=float(np.mean([r["initial_ball"] for r in long])))
    reference["informative"] = reference["retained"] > reference["initial"] and table["A"]["operational"]
    eligible = [arm for arm in protocol.METHODS[1:] if table[arm]["eligible"]]
    if eligible and reference["informative"]:
        best = max(table[arm]["ball"] for arm in eligible)
        candidates = [arm for arm in eligible if table[arm]["ball"] >= best - .02]
        nominee = min(candidates, key=lambda arm: (
            sum(r[arm]["cost"]["attention"] for r in blocks), sum(r[arm]["cost"]["wall_s"] for r in blocks),
            ("E", "D", "B", "C").index(arm)))
    else:
        nominee = None
    return dict(arms=table, reference_full=reference, nominee=nominee, valid_blocks=len(blocks))


def execute(c, preceding):
    c.operation_is("3A", "Verify Phase 3 prerequisites", 1)
    path, state = verify(c)
    model = repair.load_model(path, c.device)
    if storage.sealed(c.root, "phase3-profile-gate", verify=True) is None:
        c.recipe = replace(c.recipe, stage_hours=preceding + PROFILE_HOURS)
    prior, seeds, exploratory = phase3_calibration.exploration_inputs(EXPLORATION_SOURCE)
    settings, evidence = phase3_calibration.clean_settings(c, model, seeds)
    agents = Agents(c, state, prior, settings, evidence, exploratory)
    c.events.emit("clean-setting-bands", "gate", "3A",
                  message=f"Clean settings calibration qualified: {evidence['successes']['near']} near and "
                          f"{evidence['successes']['far']} far stops. Beginning the five-method smoke.")
    result = profile(c, model, agents, preceding)
    return screen(c, model, agents, preceding, result)


def screen(c, model, agents, preceding, result, *, require_a_lift=False, tune_owner=None, fixed_a=None):
    if not result["passed"]:
        raise campaign.Held("The sealed Phase 3A acceptance gate did not pass")
    c.recipe = replace(c.recipe, stage_hours=preceding + SCREEN_HOURS)
    variants = tune(c, model, agents, result, require_a_lift=require_a_lift, tune_owner=tune_owner, fixed_a=fixed_a)
    blocks = []
    for index in range(6):
        rows = block(c, model, agents, bank="screen", index=index, variants=variants, long=True)
        blocks.append(rows)
        c.events.emit(f"screen-{index}", "phase3_point", "3", block=index+1,
                      values={arm: rows[arm]["outcomes"]["short"]["ball"] for arm in protocol.METHODS})
        c.status(force=True)
    summary = screen_metrics(blocks)
    key = "phase3-screen"
    if storage.sealed(c.root, key, verify=True) is None:
        with storage.unit(c.root, key) as pending:
            storage.write(pending / "summary.json", dict(**summary, variants=variants))
    c.events.emit(key, "phase3_summary", "3", **summary)
    if summary["nominee"] is None:
        raise campaign.Held("All six screening blocks finished; no viable comparison for confirmation. Phase 4 not started.")
    return f"All six screen blocks finished. Development nominee: {summary['nominee']}. Phase 4 not started."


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
            cli.error("No Phase 3 campaign to stop")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    if any(p == root or p in root.parents for p in
           (campaign.ROOT, phase2_pilot.ROOT, incumbent_confirmation.ROOT, EXPLORATION_SOURCE)):
        cli.error("The Phase 3 run cannot write to a prerequisite root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    predecessor = storage.read(phase2_pilot.ROOT / "status.json")
    if predecessor["state"] != "completed":
        cli.error("Phase 2 did not complete successfully")
    preceding = predecessor["elapsed_hours"]
    original = storage.read(EXPLORATION_SOURCE / "status.json")
    if original["state"] != "held":
        cli.error("The original exploratory source must be stopped and sealed")
    with storage.locked(root):
        started = (root / "status.json").exists()
        if started and storage.read(root / "status.json")["state"] == "completed":
            cli.error("Phase 3 already completed")
        c = campaign.Campaign(root, long_fit.NOTE, replace(campaign.Recipe(), stage_hours=preceding + SCREEN_HOURS),
                              torch.device("cuda"), args.resume)
        if not started:
            c.past_hours = original["elapsed_hours"]
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        try:
            message = execute(c, preceding)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except Exception as error:
            raised = not isinstance(error, campaign.Held)
            kind = "error" if raised else "held"
            if raised:
                traceback.print_exc()
            c.events.emit(f"{kind}:{time.time_ns()}", "warning", c.phase, severity=kind,
                          message=str(error), needs_intervention=True)
            c.status(kind, force=True, message=str(error))
            if raised:
                raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
