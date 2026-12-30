"""Resume-safe Phase 1C timing repair with a finite unattended branch policy."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import campaign, foundation as visual, long_fit, repair, repair_sim, storage, teacher
from . import timing_runtime as timing


ROOT = long_fit.ROOT.with_name("foundation-timing-repair-v1")
BUDGETS = (2000, 4000, 8000, 16000)
RECIPES = ("head", "full")


def validate_inputs(c, *, smoke):
    source, parent = long_fit.EXTEND_ROOT, campaign.ROOT
    fit = long_fit.checkpoint_key("targeted", 19200)
    if storage.sealed(source, fit, verify=True) is None:
        raise RuntimeError("The 19,200-update warm start is not sealed")
    if storage.read(source / "config.json")["contract"]["sources"] != campaign.sources():
        raise RuntimeError("Prior foundation source does not match this renderer and scorer")
    manifest = dict(schema=1, smoke=smoke, parent=str(parent),
                    warm_start=str(source / "units" / fit / "fit.pt"),
                    receipts={str(folder): storage.digest(folder / "COMPLETED") for folder in
                              (source / "units" / fit, parent / "units/visual-fit")},
                    training_contract=storage.digest(repair.ROOT / "repair-contract.json"),
                    source_files={name: storage.digest(Path(__file__).with_name(name)) for name in
                                  ("timing_campaign.py", "timing_runtime.py", "long_fit.py",
                                   "repair.py", "repair_sim.py")},
                    service_contract=storage.digest(campaign.PROJECT / "demo/picar/service.py"),
                    budgets=list(BUDGETS), recipes=list(RECIPES), holdout_attempt_limit=2)
    path = c.root / "repair-contract.json"
    if path.exists() and storage.read(path) != manifest:
        raise RuntimeError("Overnight scientific inputs or timing code changed")
    if not path.exists():
        storage.write(path, manifest)
    return Path(manifest["warm_start"])


def layout_record(c, bank, task, i, *, qualification):
    scene = repair_sim.scene_for(c.seed(f"timing-repair:{bank}:{task}:{i}"), task, i,
                                 "qualification" if qualification else "collect")
    return scene


def bank(c, name, count, *, qualification=False):
    key = f"bank-{name}"
    record = storage.sealed(c.root, key, verify=True)
    if record is not None:
        return [teacher.Layout(**scene) for scene in record["accepted"]]
    c.operation_is("1C", f"Freeze {name} timing layouts", count * 2)
    accepted, rejected = [], []
    for task in teacher.CONVENTIONS:
        seen = 0
        for i in range(4 * count):
            c.guard()
            piece = f"{key}-{task}-{i:03d}"
            result = storage.sealed(c.root, piece)
            if result is None:
                scene = layout_record(c, name, task, i, qualification=qualification)
                candidate = teacher.admit_layout(scene)
                result = dict(scene=asdict(scene), accepted=candidate.admitted,
                              reasons=candidate.rejections)
                with storage.unit(c.root, piece) as pending:
                    storage.write(pending / "summary.json", result)
                c.fresh_work += int(result["accepted"])
            (accepted if result["accepted"] else rejected).append(
                result["scene"] if result["accepted"] else result)
            seen += int(result["accepted"])
            c.done = len(accepted)
            if seen == count:
                break
        if seen != count:
            raise campaign.Held(f"Could not admit enough feasible {task} layouts in {name}")
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", dict(accepted=accepted, rejected=rejected))
    return [teacher.Layout(**scene) for scene in accepted]


def counts_from_samples(samples):
    return Counter({choice: sum(len(rows) for c, rows in samples if c == choice) for choice in visual.CHOICES})


def collect(c, budget):
    minimum = budget // 4
    quotas = Counter()
    c.operation_is("1C", f"Collect {budget:,} balanced timing-aware labels", budget, rate_unit="labels")
    for i in range(40 + budget // 2):
        c.guard()
        key = f"timing-data-{i:05d}"
        record = storage.sealed(c.root, key)
        old = c.done
        fresh = record is None
        if fresh:
            samples, outcomes = [], []
            for task, choices in teacher.CONVENTIONS.items():
                if all(quotas[choice] >= minimum for choice in choices):
                    continue
                scene = layout_record(c, "training", task, i, qualification=False)
                rejections = teacher.geometry_rejections(scene)
                if rejections:
                    outcomes.append(dict(task=task, seed=scene.seed, rejections=rejections))
                    continue
                profile = "nominal" if i % 3 == 0 else "jitter"
                for choice in choices:
                    if quotas[choice] >= minimum:
                        continue
                    result, rows = timing.rollout(scene, choice, profile,
                                                  np.random.default_rng(c.seed(f"timing:draw:{task}:{i}")))
                    outcomes.append(dict(seed=scene.seed, **result))
                    if result["success"] and rows:
                        samples.append((choice, rows))
            record = {"counts": counts_from_samples(samples), "outcomes": outcomes}
            with storage.unit(c.root, key) as pending:
                if samples:
                    for name, array in visual.pack(samples).items():
                        np.save(pending / f"{name}.npy", array, allow_pickle=False)
                storage.write(pending / "summary.json", record)
        quotas.update(record["counts"])
        c.done = sum(min(minimum, quotas[k]) for k in visual.CHOICES)
        if fresh:
            c.fresh_work += c.done - old
        if all(quotas[k] >= minimum for k in visual.CHOICES):
            print(f"Collected {budget} matched labels; available {dict(quotas)}", flush=True)
            return
    raise campaign.Held(f"Teacher did not yield balanced timing labels: {quotas}")


def new_batches(root, budget):
    groups, remaining = [], [budget // 4] * 4
    for unit in sorted((root / "units").glob("timing-data-*")):
        rows = storage.sealed(root, unit.name, verify=True)
        if not sum(rows["counts"].values()):
            continue
        arrays = {k: np.load(unit / f"{k}.npy", mmap_mode="r") for k in repair.ARTIFACTS}
        indices = []
        for j, n in enumerate(remaining):
            take = np.flatnonzero(arrays["choice"] == j)[:n]
            indices.extend(take.tolist())
            remaining[j] -= len(take)
        if indices:
            groups.append((arrays, np.asarray(indices)))
        if not any(remaining):
            return groups, np.asarray([len(idx) / budget for _, idx in groups])
    raise RuntimeError("Training budget did not have the declared per-maneuver coverage")


def train(c, initial, old, prior, recipe, budget, *, smoke=False):
    key = f"timing-fit-{recipe}-{budget:05d}"
    path = c.root / "units" / key / "fit.pt"
    if storage.sealed(c.root, key, verify=True) is not None:
        return path
    total = 8 if smoke else min(7200, 2400 + budget // 2)
    c.operation_is("1C", f"Fit {recipe} with {budget:,} timing-aware labels", total, rate_unit="updates")
    model = repair.load_model(initial, c.device).train()
    if recipe == "head":
        model.encoder.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-4 if recipe == "head" else 3e-5)
    new, p_new = new_batches(c.root, budget)
    previous, p_prior = prior
    p_old = np.asarray([len(a["choice"]) for a in old], dtype=float)
    p_old /= p_old.sum()
    recovery_path = c.root / "active-timing-fit.pt"
    first = 0
    if recovery_path.exists():
        recovery = torch.load(recovery_path, weights_only=True, map_location=c.device)
        if recovery["key"] == key:
            model.load_state_dict(recovery["model"])
            opt.load_state_dict(recovery["optimizer"])
            first = recovery["update"]
    c.done = first
    for step in range(first + 1, total + 1):
        c.guard()
        rng = np.random.default_rng(c.seed(f"timing:fit:{step}"))
        a = old[int(rng.choice(len(old), p=p_old))]
        b, bi = previous[int(rng.choice(len(previous), p=p_prior))]
        d, di = new[int(rng.choice(len(new), p=p_new))]
        batches = (visual.tensors(a, rng.integers(0, len(a["choice"]), 8), c.device),
                   visual.tensors(b, rng.choice(bi, 8), c.device),
                   visual.tensors(d, rng.choice(di, 16), c.device))
        rgb, history, choice, control = [torch.cat(batch) for batch in zip(*batches, strict=True)]
        opt.zero_grad(set_to_none=True)
        loss = visual.imitation_loss(model(rgb, history, choice), control)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        c.done = step
        c.fresh_work += 1
        if step % 200 == 0 or step == total:
            with storage.atomic(recovery_path) as file:
                torch.save({"key": key, "update": step, "model": model.state_dict(),
                            "optimizer": opt.state_dict()}, file)
    with storage.unit(c.root, key) as pending:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, pending / "fit.pt")
        storage.write(pending / "summary.json", dict(recipe=recipe, labels=budget, updates=total,
                      trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    return path


def evaluate(c, path, panel, name, recipe, budget):
    model = repair.load_model(path, c.device)
    results = {}
    for profile in timing.PROFILES:
        c.operation_is("1C", f"Score {name} ({profile}) on matched closed-loop layouts", len(panel))
        rows = []
        for i, scene in enumerate(panel):
            c.guard()
            key = f"timing-score-{name}-{profile}-{i:03d}"
            record = storage.sealed(c.root, key)
            if record is None:
                result = []
                for choice in teacher.CONVENTIONS[scene.task]:
                    row, _ = timing.rollout(scene, choice, profile,
                                            np.random.default_rng(c.seed(f"timing:eval:{scene.seed}:{profile}")),
                                            policy=visual.make_policy(model, c.device))
                    result.append(row)
                record = dict(seed=scene.seed, rows=result)
                with storage.unit(c.root, key) as pending:
                    storage.write(pending / "summary.json", record)
                c.fresh_work += 1
            rows.extend(record["rows"])
            c.done = i + 1
        counts = {k: (sum(r["success"] for r in rows if r["choice"] == k),
                      sum(r["choice"] == k for r in rows)) for k in visual.CHOICES}
        misses = sum(row["lease_misses"] > 0 for row in rows)
        contacts = sum(row["unsafe_contact"] or row["target_contact"] for row in rows)
        services = [value for row in rows for value in row["service_s"]]
        p99 = float(np.quantile(services, .99))
        results[profile] = dict(counts=counts, missed=misses, contacts=contacts, inference_p99_s=p99)
        c.events.emit(f"result-{name}-{profile}", "timing_point", "1C", name=name, recipe=recipe,
                      budget=budget, profile=profile, **results[profile])
        print(f"{name} {profile}: {counts}, contacts={contacts}, expired={misses}, p99={p99:.4f}s", flush=True)
    return results


def passes(results, size):
    return (set(results) == set(timing.PROFILES)
            and all(repair_sim.qualification(r["counts"], min_trials=size)
                    and r["missed"] == 0 and r["inference_p99_s"] < .25
                    for r in results.values()))


def decision(c, model, name, budget, recipe, tried, *, smoke):
    if len(tried) >= 2:
        return False
    index = len(tried) + 1
    c.events.emit(f"timing-nominee-{index}", "gate", "1C",
                  message=f"{name} passed the development gate. Run fresh qualification attempt {index}.")
    fresh = bank(c, f"fresh-{index}", 1 if smoke else 50, qualification=True)
    result = evaluate(c, model, fresh, f"qualification-{index}-{name}", recipe, budget)
    tried.append(name)
    if not passes(result, 50):
        c.events.emit(f"timing-reject-{index}", "warning", "1C", severity="review",
                      message=f"{name} fell short on fresh qualification. Keep that panel out of selection.",
                      needs_intervention=False)
        return False
    if storage.sealed(c.root, "timing-qualified") is None:
        with storage.unit(c.root, "timing-qualified") as pending:
            storage.write(pending / "summary.json", dict(selected=str(model), sha256=storage.digest(model),
                                                         results=result, qualification_attempt=index))
    c.events.emit("timing-qualified", "gate", "1C",
                  message="Timing-aware instructed driving passed fresh nominal and jitter checks.")
    return True


def execute(c, *, smoke):
    initial = validate_inputs(c, smoke=smoke)
    size = 2 if smoke else 20
    dev = bank(c, "selection", size)
    baseline = evaluate(c, initial, dev, "baseline", "baseline", 0)
    tried = []
    if not smoke and passes(baseline, size) and decision(c, initial, "baseline", 0, "baseline", tried, smoke=smoke):
        return "Frozen student qualified under the service-compatible timing model."
    old = campaign.load_shards(campaign.ROOT, "training")
    prior = repair.batches(repair.ROOT, "targeted", long_fit.LABELS)
    for budget in ((8,) if smoke else BUDGETS):
        collect(c, budget)
        candidates = []
        for recipe in RECIPES:
            model = train(c, initial, old, prior, recipe, budget, smoke=smoke)
            name = f"{recipe}-{budget}"
            score = evaluate(c, model, dev, name, recipe, budget)
            if passes(score, size):
                robustness = min(repair.score(row) for row in score.values())
                candidates.append((robustness, recipe, model, name))
        if not smoke:
            for _, recipe, model, name in sorted(candidates, key=lambda item: -item[0]):
                if decision(c, model, name, budget, recipe, tried, smoke=smoke):
                    return f"{name} qualified under the service-compatible timing model."
            if len(tried) >= 2:
                raise campaign.Held("Two independent qualification attempts fell short; no further test-bank search")
    if smoke:
        return "Overnight timing repair smoke completed."
    raise campaign.Held("Completed both fit recipes through 16,000 timing-aware labels without qualification")


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "smoke", "status", "stop", "report"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--notebook", type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--clear-stop", action="store_true")
    args = cli.parse_args(argv)
    smoke = args.action == "smoke"
    root = (args.root or (ROOT.with_name("timing-repair-smoke-v1") if smoke else ROOT)).resolve()
    notebook = (args.notebook or (root / "smoke.ipynb" if smoke else long_fit.NOTE)).resolve()
    if args.action == "status":
        print(json.dumps(storage.read(root / "status.json"), indent=2))
        return
    if args.action == "stop":
        if not (root / "config.json").exists():
            cli.error("No timing repair to pause")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.action == "report":
        from .report import publish
        print(publish(root, notebook))
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    preceding = storage.read(long_fit.EXTEND_ROOT / "status.json")["elapsed_hours"]
    with storage.locked(root):
        resumed = (root / "status.json").exists()
        c = campaign.Campaign(root, notebook, replace(campaign.Recipe(), smoke=smoke,
                              stage_hours=.25 if smoke else min(18., preceding + 8.)),
                              torch.device("cuda"), args.resume)
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        if not resumed and not smoke:
            c.past_hours = preceding
        try:
            message = execute(c, smoke=smoke)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except campaign.Held as error:
            c.events.emit(f"hold:{time.time_ns()}", "warning", "1C", severity="hold",
                          message=str(error), needs_intervention=True)
            c.status("held", force=True, message=str(error))
        except Exception as error:
            traceback.print_exc()
            c.events.emit(f"error:{time.time_ns()}", "warning", "1C", severity="error", message=str(error))
            c.status("error", force=True, message=str(error))
            raise
        else:
            c.status("completed", force=True, message=message)


if __name__ == "__main__":
    main()
