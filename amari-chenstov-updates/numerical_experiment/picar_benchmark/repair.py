"""Versioned Phase 1C data-budget comparison, with a resumable detached runner."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import time
import traceback

import numpy as np
import torch

from . import campaign, foundation as visual, repair_sim as sim, storage, teacher


ROOT = campaign.ROOT.with_name("foundation-repair-v4")
QUEUE_PREDECESSOR = "8b71600ac04909c0758145c3facfe641161af36e30af4a55e2f658d1467ed42c"
CHOICES = visual.CHOICES
ARTIFACTS = ("rgb", "prior", "control", "choice", "first")


def load_model(path, device):
    model = visual.Student().to(device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def import_inventory(source, parent, *, complete_budget=False):
    status = storage.read(source / "status.json")
    if source == parent or status["state"] not in ("held", "paused"):
        raise RuntimeError("Reuse requires a paused or held Phase 1C run")
    prior = storage.read(source / "repair-contract.json")
    if (prior["smoke"] or Path(prior["parent"]) != parent
            or prior["parent_config"] != storage.digest(parent / "config.json")
            or prior["parent_fit"] != storage.digest(parent / "units/visual-fit/COMPLETED")
            or prior["repair_sources"]["repair_sim.py"] != storage.digest(Path(sim.__file__))):
        raise RuntimeError("Repair reuse does not match the frozen simulator and foundation")
    if storage.read(source / "config.json")["contract"]["sources"] != campaign.sources():
        raise RuntimeError("The foundation source changed")
    carry_fits = complete_budget and prior["repair_sources"]["repair.py"] == QUEUE_PREDECESSOR
    if not carry_fits and any((source / "units").glob("fit-*")):
        raise RuntimeError("Fitted units can only be carried across the verified queue-only change")
    pattern = r"layouts-curve|score-baseline-\d{3}|collect-\d{5}"
    if carry_fits:
        pattern += r"|fit-(?:ordinary|targeted)-\d{5}|score-(?:ordinary|targeted)-\d+-\d{3}"
    names = {}
    for folder in sorted((source / "units").iterdir()):
        if not re.fullmatch(pattern, folder.name):
            continue
        storage.sealed(source, folder.name)
        names[folder.name] = storage.digest(folder / "COMPLETED")
    return names


def reuse_units(c, source, names):
    c.operation_is("1C", "Verify and import completed collection and baseline units", len(names))
    for i, (key, seal) in enumerate(names.items(), 1):
        c.guard()
        source_unit = source / "units" / key
        if storage.digest(source_unit / "COMPLETED") != seal:
            raise RuntimeError(f"Original receipt changed: {key}")
        destination = c.root / "units" / key
        if destination.exists():
            if storage.digest(destination / "COMPLETED") != seal:
                raise RuntimeError(f"Imported unit differs from source: {key}")
        else:
            storage.sealed(source, key, verify=True)
            with storage.unit(c.root, key) as pending:
                for name in storage.read(source_unit / "COMPLETED"):
                    if Path(name).name != name or name in (".", "..", "COMPLETED"):
                        raise ValueError(f"Invalid source file: {name}")
                    shutil.copyfile(source_unit / name, pending / name)
            if storage.digest(destination / "COMPLETED") != seal:
                raise RuntimeError(f"Imported seal differs from source: {key}")
            c.fresh_work += 1
        c.done = i
    c.events.emit("reused-collection", "lifecycle", "1C",
                  message=f"Reused {len(names)} sealed units from {source.name}")


def build_manifest(c, parent, smoke, reuse, complete_budget):
    storage.sealed(parent, "visual-fit", verify=True)
    receipt = parent / "units/visual-fit/COMPLETED"
    contract = {"schema": 1, "parent": str(parent), "parent_fit": storage.digest(receipt),
                "parent_config": storage.digest(parent / "config.json"), "smoke": smoke,
                "complete_budget": complete_budget,
                "repair_sources": {p: storage.digest(Path(__file__).with_name(p))
                                   for p in ("repair.py", "repair_sim.py")}}
    if reuse is not None:
        contract.update(reuse_run=str(reuse),
                        reuse_units=import_inventory(reuse, parent, complete_budget=complete_budget))
    file = c.root / "repair-contract.json"
    if file.exists():
        if storage.read(file) != contract:
            raise RuntimeError("Repair source or parent changed; start a separately versioned repair")
    else:
        storage.write(file, contract)
    return contract


def needed_labels(counts, target):
    return {arm: {name for name in CHOICES if values[name] < target} for arm, values in counts.items()}


def collect(c, baseline, budget, *, smoke=False):
    target = budget // len(CHOICES)
    counts = {source: Counter() for source in ("ordinary", "targeted")}
    max_shards = 10 if smoke else 16 + budget // 2
    c.operation_is("1C", f"Collect both data sources to {budget:,} labels each", budget, rate_unit="labels")
    for shard in range(max_shards):
        c.guard()
        key = f"collect-{shard:05d}"
        sealed = storage.sealed(c.root, key)
        if sealed is None:
            need = needed_labels(counts, target)
            previous_matched = c.done
            began = time.monotonic()
            with storage.unit(c.root, key) as pending:
                data = {arm: [] for arm in counts}
                episodes = []
                for offset in range(2):
                    k = 2 * shard + offset
                    task = "stop" if offset == 0 else "passage"
                    if not any(need[arm].intersection(teacher.CONVENTIONS[task]) for arm in need):
                        continue
                    scene = sim.scene_for(c.seed(f"repair:data:{task}:{k}"), task, shard, "collect")
                    rejected = teacher.geometry_rejections(scene)
                    if rejected and not smoke:
                        episodes.append({"seed": scene.seed, "task": task, "rejected": rejected})
                        continue
                    for choice in teacher.CONVENTIONS[task]:
                        c.guard()
                        for arm in counts:
                            if choice not in need[arm]:
                                continue
                            policy = visual.make_policy(baseline, c.device) if arm == "targeted" else None
                            result, rows, labels, _ = sim.rollout(scene, choice, policy=policy,
                                                                 coaching=policy is not None)
                            episodes.append({"seed": scene.seed, "arm": arm, **result})
                            if rows and result["success"] and any(labels):
                                data[arm].append((choice, rows, labels))
                recorded = {}
                for arm, data_rows in data.items():
                    recorded[arm] = Counter()
                    if data_rows:
                        for name, arr in sim.pack(data_rows).items():
                            np.save(pending / f"{arm}-{name}.npy", arr, allow_pickle=False)
                        recorded[arm].update({choice: sum(sum(labels) for key, _, labels in data_rows if key == choice)
                                              for choice in CHOICES})
                sealed = {"counts": recorded, "episodes": episodes, "seconds": time.monotonic() - began}
                storage.write(pending / "summary.json", sealed)
        else:
            previous_matched = None
        for arm in counts:
            counts[arm].update(sealed["counts"][arm])
        c.events.emit(key, "collection", "1C", counts=sealed["counts"], seconds=sealed["seconds"])
        c.done = min(sum(min(target, arm[choice]) for choice in CHOICES) for arm in counts.values())
        if previous_matched is not None:
            c.fresh_work += c.done - previous_matched
        if shard % 8 == 0 or c.done >= budget:
            print(f"Data shard {shard + 1}: {c.done}/{budget} balanced labels per source, "
                  f"targeted {dict(counts['targeted'])}", flush=True)
        if c.done >= budget:
            return
    raise campaign.Held(f"Insufficient balanced correction coverage at {budget:,} labels: {counts}")


def batches(root, arm, budget):
    """Exact nested budgets: first k eligible labels per choice in sealed shard order."""
    remaining = [budget // len(CHOICES)] * len(CHOICES)
    groups, weights = [], []
    for path in sorted((root / "units").glob("collect-*")):
        record = storage.sealed(root, path.name, verify=True)
        if not sum(record["counts"][arm].values()):
            continue
        arrays = {key: np.load(path / f"{arm}-{key}.npy", mmap_mode="r") for key in (*ARTIFACTS, "labeled")}
        indices = []
        for i, n in enumerate(remaining):
            selected = np.flatnonzero((arrays["choice"] == i) & arrays["labeled"])[:n]
            remaining[i] -= len(selected)
            indices.extend(selected.tolist())
        if indices:
            groups.append((arrays, np.asarray(indices)))
            weights.append(len(indices))
        if not any(remaining):
            break
    if any(remaining):
        raise ValueError(f"Incomplete matched labels for {arm}: {remaining}")
    return groups, np.asarray(weights, dtype=float) / budget


def fit(c, parent_model, old_data, arm, budget, *, smoke=False):
    key = f"fit-{arm}-{budget:05d}"
    done = storage.sealed(c.root, key, verify=True)
    path = c.root / "units" / key / "fit.pt"
    if done is not None:
        return path
    updates = 4 if smoke else 1200
    c.operation_is("1C", f"Fit {arm} at +{budget:,} labels", updates, rate_unit="updates")
    began = time.monotonic()
    additional, probabilities = batches(c.root, arm, budget)
    p_old = np.asarray([len(a["choice"]) for a in old_data], dtype=float)
    p_old /= p_old.sum()
    model = load_model(parent_model, c.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    recovery = c.root / "active-fit.pt"
    first = 0
    if recovery.exists():
        record = torch.load(recovery, weights_only=True, map_location=c.device)
        if record["key"] == key:
            first = record["update"]
            model.load_state_dict(record["model"])
            optimizer.load_state_dict(record["optimizer"])
    for update in range(first + 1, updates + 1):
        c.guard()
        rng = np.random.default_rng(c.seed(f"repair:fit:{update}"))
        old = old_data[int(rng.choice(len(old_data), p=p_old))]
        new, choices = additional[int(rng.choice(len(additional), p=probabilities))]
        old_batch = visual.tensors(old, rng.integers(0, len(old["choice"]), 16), c.device)
        new_batch = visual.tensors(new, rng.choice(choices, size=16), c.device)
        rgb, prior, choice, controls = [torch.cat(pair) for pair in zip(old_batch, new_batch, strict=True)]
        optimizer.zero_grad(set_to_none=True)
        loss = visual.imitation_loss(model(rgb, prior, choice), controls)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        c.done = update
        c.fresh_work += 1
        if update % 200 == 0 or update == updates:
            with storage.atomic(recovery) as file:
                torch.save({"key": key, "update": update, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict()}, file)
    with storage.unit(c.root, key) as pending:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, pending / "fit.pt")
        storage.write(pending / "summary.json", {"arm": arm, "budget": budget, "updates": updates,
                                                 "invocation_seconds": time.monotonic() - began})
    return path


def bank(c, name, per_task):
    key = f"layouts-{name}"
    done = storage.sealed(c.root, key, verify=True)
    if done is None:
        c.operation_is("1C", f"Admit {name} layouts before policy evaluation", 2 * per_task)
        accepted, rejected = [], []
        for task in teacher.CONVENTIONS:
            seen = 0
            for i in range(per_task * 3):
                c.guard()
                scene = sim.scene_for(c.seed(f"repair:eval:{name}:{task}:{i}"), task, i, name)
                judge = teacher.admit_layout(scene)
                if judge.admitted:
                    accepted.append(teacher.asdict(scene))
                    c.done += 1
                    c.fresh_work += 1
                    seen += 1
                    if seen >= per_task:
                        break
                else:
                    rejected.append({"layout": teacher.asdict(scene), "rejections": judge.rejections})
            if seen < per_task:
                raise campaign.Held(f"Couldn't admit {per_task} {task} layouts in {name}")
        done = {"accepted": accepted, "rejected": rejected}
        with storage.unit(c.root, key) as pending:
            storage.write(pending / "summary.json", done)
    return [teacher.Layout(**row) for row in done["accepted"]]


def evaluate(c, model_path, scenes, label, arm, budget, *, delay=0):
    model = load_model(model_path, c.device)
    c.operation_is("1C", f"Score {label} on matched closed-loop starts", len(scenes))
    outcomes, elapsed, media = [], 0., []
    for i, scene in enumerate(scenes):
        c.guard()
        key = f"score-{label}-{i:03d}"
        result = storage.sealed(c.root, key)
        if result is None:
            began = time.monotonic()
            capture = i in (0, len(scenes) // 2) and budget in (0, 4000) and not delay
            rows, clips = [], {}
            for choice in teacher.CONVENTIONS[scene.task]:
                row, _, _, frames = sim.rollout(scene, choice, policy=visual.make_policy(model, c.device),
                                                delay_s=delay, capture_media=capture)
                rows.append(row)
                if frames:
                    clips[choice] = frames
            with storage.unit(c.root, key) as pending:
                for choice, frames in clips.items():
                    sim.write_clip(pending / f"{choice}.gif", frames, choice)
                result = {"layout": scene.seed, "rows": rows, "seconds": time.monotonic() - began,
                          "clips": [{"label": f"{choice}: {next(row['reason'] for row in rows if row['choice'] == choice)}",
                                     "path": f"units/{key}/{choice}.gif"} for choice in clips]}
                storage.write(pending / "summary.json", result)
            c.fresh_work += 1
        outcomes.extend(result["rows"])
        media.extend(result.get("clips", ()))
        elapsed += result["seconds"]
        c.done = i + 1
    counts = {choice: (sum(row["success"] for row in outcomes if row["choice"] == choice),
                       sum(row["choice"] == choice for row in outcomes)) for choice in CHOICES}
    service = float(np.quantile([s for row in outcomes for s in row["service_s"]], .99))
    event = {"arm": arm, "budget": budget, "panel": label, "counts": counts,
             "seconds": elapsed, "service_p99_s": service, "delay_s": delay, "clips": media,
             "contacts": {choice: sum(row["target_contact"] or row["unsafe_contact"] for row in outcomes
                                       if row["choice"] == choice) for choice in CHOICES}}
    c.events.emit(f"result-{label}", "repair_point", "1C", **event)
    print(f"{label}: {counts}; {elapsed:.1f}s; p99 service {service:.4f}s", flush=True)
    return event


def score(row):
    rates = [k / n for k, n in row["counts"].values()]
    return min(min(rates) / .8, (sum(rates) / len(rates)) / .9)


def extension_warranted(recent, earlier):
    # Require progress within an arm, not an apparent gain caused by switching arms.
    by_arm = {row["arm"]: score(row) for row in earlier}
    return any(score(row) >= .76 and score(row) - by_arm[row["arm"]] >= .035 for row in recent)


def execute(c, parent, *, smoke, reuse=None, complete_budget=False):
    manifest = build_manifest(c, parent, smoke, reuse, complete_budget)
    if reuse is not None:
        reuse_units(c, reuse, manifest["reuse_units"])
    parent_model = parent / "units/visual-fit/best.pt"
    old_data = campaign.load_shards(parent, "training")
    baseline = load_model(parent_model, c.device)
    baseline_panel = bank(c, "curve", 2 if smoke else 16)
    evaluate(c, parent_model, baseline_panel, "baseline", "baseline", 0)
    trials = []
    for budget in ((4,) if smoke else (1000, 2000, 4000, 8000, 16000)):
        c.guard()
        if budget > 4000 and not complete_budget:
            current = [row for _, row in trials if row["budget"] == budget // 2]
            previous = [row for _, row in trials if row["budget"] == budget // 4]
            if not extension_warranted(current, previous):
                raise campaign.Held("More labels not queued: lowest maneuver still too far from target "
                                    "or no improving direction on the matched curve. Review braking and contacts.")
        collect(c, baseline, budget, smoke=smoke)
        for arm in ("ordinary", "targeted"):
            path = fit(c, parent_model, old_data, arm, budget, smoke=smoke)
            event = evaluate(c, path, baseline_panel, f"{arm}-{budget}", arm, budget)
            trials.append((path, event))
        if not smoke and (complete_budget or budget >= 4000) and max(score(e) for _, e in trials) >= 1:
            break
    if smoke:
        delayed, *_ = sim.rollout(sim.scene_for(23, "stop", 0, "qualification"), "far", delay_s=.1)
        if not delayed["success"]:
            raise RuntimeError("Delayed-action teacher smoke did not finish a clean far stop")
        return
    best, event = max(trials, key=lambda pair: (score(pair[1]), -pair[1]["budget"]))
    if score(event) < 1:
        raise campaign.Held("Development curve ended without a foundation candidate at target")
    scenes = bank(c, "qualification", 50)
    nominal = evaluate(c, best, scenes, "qualification-nominal", event["arm"], event["budget"])
    delayed = evaluate(c, best, scenes, "qualification-delayed", event["arm"], event["budget"], delay=.1)
    if not all(sim.qualification(row["counts"]) and row["service_p99_s"] < .9 for row in (nominal, delayed)):
        raise campaign.Held("Fresh nominal or delayed-action panel did not meet the foundation thresholds")
    if storage.sealed(c.root, "driving-qualified") is None:
        with storage.unit(c.root, "driving-qualified") as pending:
            storage.write(pending / "summary.json", {"selected": str(best.relative_to(c.root)),
                                                    "sha256": storage.digest(best), "nominal": nominal,
                                                    "delayed": delayed})
    c.events.emit("driving-qualified", "gate", "1C", message="Instructed driving passed both qualification panels. "
                  "Proceed to the ordinary-cue and initialization checks before personalization.")
    raise campaign.Held("Instructed driving cleared qualification; ordinary-cue and incumbent initialization "
                        "are still required before Phase 2. No approval needed to implement these checks.")


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "smoke", "status", "stop", "report"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--parent", type=Path, default=campaign.ROOT)
    cli.add_argument("--reuse", type=Path, help="Paused or held repair to import without modifying it")
    cli.add_argument("--complete-budget", action="store_true",
                     help="Continue to 16,000 per source despite a plateau unless a fit qualifies earlier")
    cli.add_argument("--notebook", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--clear-stop", action="store_true")
    args = cli.parse_args(argv)
    smoke = args.action == "smoke"
    reuse = args.reuse.resolve() if args.reuse else None
    if smoke and reuse is not None:
        cli.error("--reuse is only supported for production runs")
    root = (args.root or (ROOT.with_name("repair-smoke-" + args.device) if smoke else ROOT)).resolve()
    note = (args.notebook or (root / "smoke.ipynb" if smoke else campaign.NOTEBOOK)).resolve()
    if args.action == "status":
        print(json.dumps(storage.read(root / "status.json"), indent=2))
        return
    if args.action == "report":
        from .report import publish
        print(publish(root, note))
        return
    if args.action == "stop":
        if not root.is_dir():
            cli.error("No repair run")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with storage.locked(root):
        had_status = (root / "status.json").exists()
        c = campaign.Campaign(root, note, replace(campaign.Recipe(), stage_hours=.25 if smoke else 18.,
                                                  smoke=smoke), torch.device(args.device), args.resume)
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        try:
            if reuse is not None and not had_status:
                c.past_hours += storage.read(reuse / "status.json")["elapsed_hours"]
            execute(c, args.parent.resolve(), smoke=smoke, reuse=reuse, complete_budget=args.complete_budget)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except campaign.Held as error:
            c.events.emit(f"hold:{time.time_ns()}", "warning", c.phase, severity="hold",
                          message=str(error), needs_intervention=True)
            c.status("held", force=True, message=str(error))
        except Exception as error:
            traceback.print_exc()
            c.events.emit(f"error:{time.time_ns()}", "warning", c.phase, severity="error", message=str(error))
            c.status("error", force=True, message=str(error))
            raise
        else:
            c.status("completed", force=True, message="Phase 1C smoke completed")


if __name__ == "__main__":
    main()
