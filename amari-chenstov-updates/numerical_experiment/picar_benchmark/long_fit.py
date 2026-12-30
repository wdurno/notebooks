"""Plan 24 Phase 1C: change only the number of optimizer updates."""

from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import campaign, foundation as visual, repair, repair_sim, storage, teacher


ROOT = repair.ROOT.with_name("foundation-long-fit-v1")
EXTEND_ROOT = ROOT.with_name("foundation-targeted-long-fit-v1")
EXTEND_PREDECESSOR = "32c33137e4632be582df3ff8d78347d9a651d54185caf5fa0e2bb6ed38d72820"
NOTE = campaign.NOTEBOOK.with_name("plan24_results.ipynb")
ARMS = ("ordinary", "targeted")
LABELS = 16_000
UPDATES = (1200, 2400, 4800, 9600)
EXTENSION = (14400, 19200)


def states_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[key].cpu(), b[key].cpu()) for key in a)


def prior_results(source):
    rows = {}
    with (source / "events.jsonl").open() as book:
        for line in book:
            event = json.loads(line)
            if event["type"] == "repair_point":
                rows[event["panel"]] = event
    expected = {"baseline", *(f"{arm}-{n}" for arm in ARMS for n in (1000, 2000, 4000, 8000, LABELS))}
    if set(rows) != expected:
        raise RuntimeError("Expected both completed data-budget trajectories, including 16,000 labels")
    return rows


def verify_manifest(c, source, parent, *, continuation=None):
    if c.root in (source, parent):
        raise RuntimeError("Follow-up must use a separate output directory")
    prior = storage.read(source / "repair-contract.json")
    state = storage.read(source / "status.json")
    if (state["state"] != "held" or prior["smoke"]
            or Path(prior["parent"]) != parent or prior["parent_config"] != storage.digest(parent / "config.json")
            or not (c.device.type == "cuda" and state["device"] == "cuda")):
        raise RuntimeError("Need the completed, paused-for-review CUDA repair on the same parent")
    here = Path(__file__).parent
    if (any(storage.digest(here / filename) != digest for filename, digest in prior["repair_sources"].items())
            or campaign.sources() != storage.read(source / "config.json")["contract"]["sources"]):
        raise RuntimeError("Frozen Phase 1C scientific source mismatch")
    source_keys = ["layouts-curve", *(f"fit-{arm}-{LABELS:05d}" for arm in ARMS)]
    for key in source_keys:
        if storage.sealed(source, key, verify=True) is None:
            raise RuntimeError(f"No sealed input {key}")
    storage.sealed(parent, "visual-fit", verify=True)
    if prior["parent_fit"] != storage.digest(parent / "units/visual-fit/COMPLETED"):
        raise RuntimeError("Initial student receipt changed")
    contract = {"schema": 1, "parent": str(parent), "data_run": str(source), "updates": list(UPDATES),
                "source": storage.digest(Path(__file__)), "data_contract": storage.digest(source / "repair-contract.json"),
                "data_events": storage.digest(source / "events.jsonl"),
                "receipts": {key: storage.digest(source / "units" / key / "COMPLETED") for key in source_keys}}
    if continuation is not None:
        previous = storage.read(continuation / "repair-contract.json")
        for key in ("parent", "data_run", "data_contract", "data_events", "receipts"):
            if previous[key] != contract[key]:
                raise RuntimeError(f"Continuation inputs differ from the previous run: {key}")
        if (previous["source"] != EXTEND_PREDECESSOR or previous["updates"] != list(UPDATES)
                or storage.read(continuation / "status.json")["state"] != "held"):
            raise RuntimeError("Expected the completed original longer-fit run to be held")
        recovery_path = continuation / "recovery-targeted.pt"
        checkpoint = checkpoint_key("targeted", UPDATES[-1])
        if storage.sealed(continuation, checkpoint, verify=True) is None:
            raise RuntimeError("Continuation checkpoint is not sealed")
        recovery = torch.load(recovery_path, weights_only=True, map_location="cpu")
        model = torch.load(continuation / "units" / checkpoint / "fit.pt", weights_only=True, map_location="cpu")
        if recovery["update"] != UPDATES[-1] or not states_equal(recovery["model"], model):
            raise RuntimeError("Recovery is not at the sealed targeted checkpoint")
        contract.update(updates=list(EXTENSION), continuation=str(continuation),
                        continuation_events=storage.digest(continuation / "events.jsonl"),
                        continuation_recovery=storage.digest(recovery_path),
                        continuation_receipt=storage.digest(continuation / "units" / checkpoint / "COMPLETED"))
    contract_path = c.root / "repair-contract.json"
    if contract_path.exists() and storage.read(contract_path) != contract:
        raise RuntimeError("Long-fit inputs or recipe changed")
    if not contract_path.exists():
        storage.write(contract_path, contract)


def checkpoint_key(arm, update):
    return f"fit-long-{arm}-{update:05d}"


def train(c, source, initial, old_data, arm, *, updates=UPDATES, carry=None):
    all_keys = {u: checkpoint_key(arm, u) for u in updates}
    output = {u: c.root / "units" / k / "fit.pt" for u, k in all_keys.items()}
    if all(storage.sealed(c.root, key, verify=True) is not None for key in all_keys.values()):
        return output
    c.operation_is("1C", f"Long fit: {arm}, 16,000 labels", updates[-1], rate_unit="updates")
    began = time.monotonic()
    new_data, p_new = repair.batches(source, arm, LABELS)
    p_old = np.asarray([len(a["choice"]) for a in old_data], dtype=float)
    p_old /= p_old.sum()
    model = repair.load_model(initial, c.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    last_file = c.root / f"recovery-{arm}.pt"
    first = 0
    recovery_path = last_file if last_file.exists() else carry
    if recovery_path is not None:
        recovery = torch.load(recovery_path, weights_only=True, map_location=c.device)
        first = recovery["update"]
        if any(storage.sealed(c.root, all_keys[u], verify=True) is None for u in updates if u <= first):
            raise RuntimeError("Recovery would skip an unsealed checkpoint")
        model.load_state_dict(recovery["model"])
        optimizer.load_state_dict(recovery["optimizer"])
    c.done = first
    for update in range(first + 1, updates[-1] + 1):
        c.guard()
        # The original Phase 1C sampler is keyed solely by update, even on restart.
        rng = np.random.default_rng(c.seed(f"repair:fit:{update}"))
        old = old_data[int(rng.choice(len(old_data), p=p_old))]
        new, choices = new_data[int(rng.choice(len(new_data), p=p_new))]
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
        if update in all_keys:
            weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if update == UPDATES[0]:
                original = torch.load(source / "units" / f"fit-{arm}-{LABELS:05d}" / "fit.pt",
                                      weights_only=True, map_location="cpu")
                if not states_equal(weights, original):
                    raise RuntimeError(f"{arm} did not reproduce the archived 1,200-update weights")
                print(f"{arm}: archived 1,200-update weights matched exactly", flush=True)
            key = all_keys[update]
            if storage.sealed(c.root, key, verify=True) is None:
                with storage.unit(c.root, key) as pending:
                    torch.save(weights, pending / "fit.pt")
                    storage.write(pending / "summary.json",
                                  {"arm": arm, "labels": LABELS, "update": update,
                                   "invocation_seconds": time.monotonic() - began,
                                   "minibatch_loss": float(loss.detach())})
            elif not states_equal(weights, torch.load(output[update], weights_only=True, map_location="cpu")):
                raise RuntimeError("Replayed weights differ from sealed long-fit checkpoint")
            print(f"Sealed {arm} fit at {update:,} updates", flush=True)
        if update % 200 == 0:
            with storage.atomic(last_file) as file:
                torch.save({"update": update, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict()}, file)
    return output


def execute(c, source, parent, *, continuation=None):
    verify_manifest(c, source, parent, continuation=continuation)
    references = list(prior_results(source).values())
    if continuation is not None:
        with (continuation / "events.jsonl").open() as journal:
            references.extend(event for event in map(json.loads, journal)
                              if event["type"] == "repair_point" and event["panel"].startswith("long-"))
    for event in references:
        c.events.emit(event["id"], "repair_point", "1C",
                      **{k: v for k, v in event.items() if k not in ("type", "id", "phase", "time", "clips")})
    old_data = campaign.load_shards(parent, "training")
    panel = storage.sealed(source, "layouts-curve", verify=True)
    scenes = [teacher.Layout(**row) for row in panel["accepted"]]
    initial = parent / "units/visual-fit/best.pt"
    results = []
    if continuation is not None:
        carry = continuation / "recovery-targeted.pt"
        for i, update in enumerate(EXTENSION):
            path = train(c, source, initial, old_data, "targeted", updates=EXTENSION[:i + 1], carry=carry)[update]
            row = repair.evaluate(c, path, scenes, f"long-targeted-{update}", "targeted", LABELS)
            results.append((path, row))
            if repair.score(row) >= 1:
                break
    else:
        for arm in ARMS:
            fits = train(c, source, initial, old_data, arm)
            for update in UPDATES[1:]:
                path = fits[update]
                row = repair.evaluate(c, path, scenes, f"long-{arm}-{update}", arm, LABELS)
                results.append((path, row))
    best, event = max(results, key=lambda pair: repair.score(pair[1]))
    score = repair.score(event)
    c.events.emit("long-fit-decision", "gate", "1C",
                  message=f"Best longer checkpoint: {event['panel']}; counts {event['counts']}")
    if score < 1:
        message = ("Targeted continuation completed; neither checkpoint met the driving gate" if continuation
                   else "Both longer-fit curves completed; no development checkpoint met the driving gate")
        raise campaign.Held(message)
    qualify = repair.bank(c, "qualification", 50)
    nominal = repair.evaluate(c, best, qualify, "qualification-nominal", event["arm"], LABELS)
    delayed = repair.evaluate(c, best, qualify, "qualification-delayed", event["arm"], LABELS, delay=.1)
    if not all(repair_sim.qualification(row["counts"]) and row["service_p99_s"] < .9
               for row in (nominal, delayed)):
        raise campaign.Held("Long fit reached development targets but did not qualify on the fresh panels")
    if storage.sealed(c.root, "driving-qualified") is None:
        with storage.unit(c.root, "driving-qualified") as pending:
            storage.write(pending / "summary.json", {"selected": str(best.relative_to(c.root)),
                                                    "sha256": storage.digest(best), "nominal": nominal,
                                                    "delayed": delayed})
    raise campaign.Held("Instructed driving qualified; ordinary-cue and incumbent readiness remain before Phase 2")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status", "stop", "report"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--extend-targeted", action="store_true",
                        help="Continue the sealed targeted fit from 9,600 to at most 19,200 updates")
    parser.add_argument("--source", type=Path, default=repair.ROOT)
    parser.add_argument("--parent", type=Path, default=campaign.ROOT)
    parser.add_argument("--notebook", type=Path, default=NOTE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    args = parser.parse_args(argv)
    continuation = ROOT if args.extend_targeted else None
    root = (args.root or (EXTEND_ROOT if continuation is not None else ROOT)).resolve()
    if args.action == "status":
        print(json.dumps(storage.read(root / "status.json"), indent=2))
        return
    if args.action == "stop":
        if not (root / "config.json").exists():
            parser.error("No longer-fit run to pause")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.action == "report":
        from .report import publish
        print(publish(root, args.notebook))
        return
    if args.clear_stop and not args.resume:
        parser.error("--clear-stop requires --resume")
    source, parent = args.source.resolve(), args.parent.resolve()
    if root in (source, parent, continuation):
        parser.error("Output must not overwrite an input run")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with storage.locked(root):
        resumed = (root / "status.json").exists()
        c = campaign.Campaign(root, args.notebook.resolve(), replace(campaign.Recipe(), stage_hours=18.),
                              torch.device("cuda"), args.resume)
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        if not resumed:
            c.past_hours = storage.read((continuation or source) / "status.json")["elapsed_hours"]
        try:
            execute(c, source, parent, continuation=continuation)
        except campaign.Paused as error:
            c.status("paused", force=True, message=str(error))
        except campaign.Held as error:
            c.events.emit(f"hold:{time.time_ns()}", "warning", "1C", severity="hold", message=str(error),
                          needs_intervention=True)
            c.status("held", force=True, message=str(error))
        except Exception as error:
            traceback.print_exc()
            c.events.emit(f"error:{time.time_ns()}", "warning", "1C", severity="error", message=str(error))
            c.status("error", force=True, message=str(error))
            raise


if __name__ == "__main__":
    main()
