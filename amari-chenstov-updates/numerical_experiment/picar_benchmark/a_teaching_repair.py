"""Bounded, separately versioned A correction/retention development repair."""

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import time
import traceback

import numpy as np
import torch

from . import (campaign, incumbent_confirmation, long_fit, phase2_pilot, phase3_a_repair,
               phase3_protocol as protocol, phase3_screen, repair, storage, teacher)
from .a_teaching_learner import Agent, CONDITIONS
from .phase3_sim import rollout
from .phase3_types import Frame


SOURCE = phase3_a_repair.ROOT
ROOT = SOURCE.with_name("a-teaching-repair-v1")
LIMIT_HOURS = 3.
DEVELOPMENT_TAG = "tune-00"
OWNERS = ({"stop": "far", "passage": "right", "dock": "far"},
          {"stop": "near", "passage": "left", "dock": "near"})


def queue_state(source, root):
    if (root / "STOP").exists() or (source / "STOP").exists():
        return "paused"
    path = source / "status.json"
    status = storage.read(path) if path.exists() else {}
    if status.get("state") in ("paused", "error"):
        return status["state"]
    if status.get("state") in ("held", "completed"):
        if storage.sealed(source, "phase3-screen", verify=True) is not None:
            return "ready"
        return "held"
    return "waiting"


def latest_status(root):
    records = [storage.read(root / name) for name in ("status.json", "queue.json")
               if (root / name).exists()]
    if not records:
        return {"state": "not_started"}
    return max(records, key=lambda item: item.get("updated_at", ""))


@contextmanager
def reserve_after_panel(source, root, *, wait):
    """Wait without a CUDA context; reserve the old writer lock during repair."""
    if not (source / ".run.lock").exists():
        raise campaign.Held("The panel writer lock is missing")
    with (source / ".run.lock").open("r+b") as stream:
        while True:
            state = queue_state(source, root)
            if state in ("paused", "error", "held"):
                raise campaign.Paused("Panel paused, interrupted, or held before completion; repair remains queued")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not wait:
                    raise campaign.Held("The panel still owns the GPU; use --wait-for-panel")
            else:
                state = queue_state(source, root)
                if state == "ready":
                    try:
                        yield
                    finally:
                        fcntl.flock(stream, fcntl.LOCK_UN)
                    return
                fcntl.flock(stream, fcntl.LOCK_UN)
                if state in ("paused", "error", "held"):
                    raise campaign.Paused("Panel stopped before completion; repair remains queued")
                # An absent writer with a running heartbeat indicates an
                # interruption, not permission to claim an idle GPU.
                raise campaign.Paused("Panel has no writer but has not sealed completion; resume it first")
            storage.write(root / "queue.json", dict(state="queued", updated_at=storage.now(),
                          process_id=os.getpid(), waiting_for=str(source), active_compute_hours=0.,
                          message="Waiting for the six-block panel; no CUDA allocation or training"))
            time.sleep(5.)


class Campaign(campaign.Campaign):
    def __init__(self, *args, panel_hours, preceding_hours, **kwargs):
        self.panel_hours, self.preceding_hours = panel_hours, preceding_hours
        super().__init__(*args, **kwargs)

    def status(self, state="running", *, force=False, message=None):
        now = time.monotonic()
        if not force and now - self.last_status < 5:
            return
        elapsed = self.past_hours + (now - self.start) / 3600
        value = dict(run_id=self.root.name, state=state, status=state, phase="3A repair",
                     operation=self.operation, done=self.done, total=self.total,
                     updated_at=storage.now(), process_id=os.getpid(), device=str(self.device),
                     elapsed_hours=elapsed, stage_limit_hours=self.recipe.stage_hours,
                     phase3_elapsed_hours=self.panel_hours - self.preceding_hours + elapsed,
                     phase3_cap_hours=phase3_screen.SCREEN_HOURS,
                     free_gib=round(shutil.disk_usage(self.root).free / campaign.GIB, 1),
                     message=message, log=self.log, phase4=False)
        storage.write(self.status_file, value)
        self.last_status = now
        if force or now - self.last_report >= 60:
            try:
                from .a_teaching_report import publish
                self.live_note = publish(self.root, self.live_note)
                self.last_warning = None
            except Exception as error:
                warning = str(error)
                if warning != self.last_warning:
                    self.events.emit(f"publisher:{time.time_ns()}", "warning", "3A repair", message=warning)
                self.last_warning = warning
            self.last_report = now
            if self.live_note != self.note:
                storage.write(self.root / "notebook-location.json", {"path": str(self.live_note)})

    def guard(self):
        super().guard()
        active = self.past_hours + (time.monotonic() - self.start) / 3600
        if self.panel_hours - self.preceding_hours + active >= phase3_screen.SCREEN_HOURS:
            raise campaign.Held("Combined Phase 3 allowance reached; resumable artifacts preserved")


class Agents:
    issue_first = True

    def __init__(self, c, state):
        self.c, self.state = c, state

    def create(self, arm, tag, variant=0):
        if arm != "A":
            raise ValueError("This repair contains A conditions only")
        return Agent(self.c.device, self.c.seed(f"p3:learner:{tag}:A"), self.state, variant=variant)


def inputs(c):
    original = storage.read(SOURCE / "repair-contract.json")
    # Keep original resumption valid and verify that the shared path really
    # is the scientific implementation used by the panel.
    for filename, digest in original["code"].items():
        if storage.digest(campaign.PROJECT / filename) != digest:
            raise RuntimeError(f"Panel scientific source changed: {filename}")
    init = incumbent_confirmation.ROOT / "units/incumbent-initialized"
    storage.sealed(incumbent_confirmation.ROOT, "incumbent-initialized", verify=True)
    model_path = phase2_pilot.qualified_model(incumbent_confirmation.ROOT)
    if (storage.digest(init / "COMPLETED") != original["initial"]
            or storage.digest(model_path) != original["model_sha256"]):
        raise RuntimeError("The initialized model or archive differs")
    recipe = storage.read(SOURCE / "config.json")["contract"]["recipe"]
    if any(recipe[k] != getattr(c.recipe, k) for k in ("seed", "width", "height")):
        raise RuntimeError("Paired development seed or rendering dimensions differ")
    keys = [f"bank-p3-{DEVELOPMENT_TAG}-{name}" for name in ("train", "test", "dock-train", "dock-test")]
    keys += [p.name for p in sorted((SOURCE / "units").glob("p3-tune-00-A-v1-teach-*"))]
    keys += ["p3-tune-00-A-v1-result"]
    receipts = {}
    for key in keys:
        if storage.sealed(SOURCE, key, verify=True) is None:
            raise RuntimeError(f"Missing sealed development input {key}")
        receipts[key] = storage.digest(SOURCE / "units" / key / "COMPLETED")
    here = Path(__file__).parent
    files = [here / n for n in ("a_teaching_repair.py", "a_teaching_learner.py", "a_teaching_diagnostics.py")]
    contract = dict(schema=1, source=str(SOURCE), initial=storage.digest(init / "COMPLETED"),
                    model_sha256=storage.digest(model_path), source_contract=storage.digest(SOURCE / "repair-contract.json"),
                    development_receipts=receipts, development_tag=DEVELOPMENT_TAG,
                    variants=[asdict(x) for x in CONDITIONS], validation_owners=list(OWNERS),
                    code={str(p.relative_to(campaign.PROJECT)): storage.digest(p) for p in files},
                    shared_code=original["code"], stage_hours=LIMIT_HOURS, phase4=False,
                    target=dict(generic=.8, retained=.6, dock=.7, nondefault_gain=.2),
                    ledger=dict(panel_hours=c.panel_hours, preceding_hours=c.preceding_hours))
    file = c.root / "a-teaching-contract.json"
    if file.exists() and storage.read(file) != contract:
        raise RuntimeError("A correction repair inputs or numerical code changed; use a new version")
    if not file.exists():
        storage.write(file, contract)
    state = torch.load(init / "state.pt", weights_only=True, map_location="cpu")
    return repair.load_model(model_path, c.device), Agents(c, state)


def development_banks():
    banks = {}
    for role in ("train", "test", "dock-train", "dock-test"):
        manifest = storage.sealed(SOURCE, f"bank-p3-{DEVELOPMENT_TAG}-{role}", verify=True)
        banks[role] = [teacher.Layout(**r) for r in manifest["accepted"]]
    training, test = ({task: [r for r in banks[role] if r.task == task]
                       for task in ("stop", "passage")} for role in ("train", "test"))
    training["dock"] = [r for r in banks["dock-train"] if r.task == "stop"]
    test["dock"] = [r for r in banks["dock-test"] if r.task == "stop"]
    return training, test


def verify_fresh_banks(banks):
    """Only layout identities, never screening outcomes, enter this audit."""
    used = set()
    for path in (SOURCE / "units").glob("bank-p3-*"):
        value = storage.sealed(SOURCE, path.name)
        if isinstance(value, dict) and isinstance(value.get("accepted"), list):
            used.update(row["seed"] for row in value["accepted"])
    fresh = [scene.seed for partition in banks for scenes in partition.values() for scene in scenes]
    if len(fresh) != len(set(fresh)) or used.intersection(fresh):
        raise RuntimeError("Fresh development layouts overlap a source bank")


@torch.no_grad()
def warmup(c, model, agents):
    start = time.monotonic()
    model.encoder(torch.zeros((1, 3, c.recipe.height, c.recipe.width), device=c.device))
    model.actor(torch.zeros((1, model.actor[0].in_features), device=c.device))
    frame = Frame("stop", torch.zeros(2, 96), torch.tensor([[0., .3], [0., .3]]), 0., None, 0.)
    for variant in range(len(CONDITIONS)):
        agent = agents.create("A", "startup", variant)
        before = agent.state_dict()
        agent.propose(frame, explore=False)
        if not phase3_screen.same(before, agent.state_dict()):
            raise RuntimeError("Pre-arm warmup changed learner state")
    torch.cuda.synchronize(c.device)
    with storage.unit(c.root, f"warmup-{time.time_ns()}") as pending:
        storage.write(pending / "summary.json", dict(seconds=time.monotonic()-start, acquired=0, updates=0))


def seal(c, key, summary):
    existing = storage.sealed(c.root, key, verify=True)
    if existing is not None:
        if existing != summary:
            raise RuntimeError(f"Completed summary differs: {key}")
        return existing
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", summary)
    c.status(force=True)
    return summary


def preflight(c, model, agents):
    key = "a-teaching-smoke"
    kept = storage.sealed(c.root, key, verify=True)
    if kept is not None:
        if not kept["passed"]:
            raise campaign.Held("A correction smoke failed; preserve it and repair separately")
        return
    c.operation_is("3A repair", "Validate correction replay, retirement and independent restore", 2)
    banks, _ = protocol.panel(c, "a-teaching-smoke", mini=True)
    rows = []
    for variant in (0, 3):
        agent = agents.create("A", "a-teaching-smoke", variant)
        row, _ = rollout(model, c.device, banks["stop"][0], "far", agent,
                         c.seed("a-teaching-smoke:stop"), phase="teach", train=True,
                         teach=True, limit=24, issue_first=True)
        phase3_screen.assert_restore(agents, "A", "a-teaching-smoke", variant, agent)
        stats = agent.stats()
        valid = (protocol.verify_trace(row) and row["p99_s"] < 1. and row["late"] == 0
                 and row["lease_misses"] == 0 and stats["provenance_ok"] and stats["fits"] > 0)
        rows.append(dict(variant=variant, passed=bool(valid), stats=stats, row=row))
        c.done += 1
        c.guard()
    result = seal(c, key, dict(passed=all(r["passed"] for r in rows), rows=rows))
    if not result["passed"]:
        raise campaign.Held("A correction smoke failed timing, provenance or state restoration")


def measure(c, tag, variant, row):
    val = row["outcomes"]["short"]
    stats = val["stats"]
    start = storage.sealed(c.root, f"p3-{tag}-A-v{variant}-start", verify=True)
    return dict(label=CONDITIONS[variant].label, variant=variant, initial=val["initial_ball"],
                acquisition=val["ball_before"], retained=val["ball"], dock=val["dock"],
                generic=val["old"], generic_before=val["old_before"], contacts=val["contacts"],
                initial_generic=protocol.rate(start, ("stop", "passage"), "common"),
                operational=phase3_screen.operational(row),
                provenance_ok=bool(stats["provenance_ok"] and phase3_a_repair.provenance(c, f"p3-{tag}-A-v{variant}")),
                fd_hits=stats["fd_fits"], ewc_hits=stats["ewc_fits"], seconds=row["cost"]["wall_s"],
                acquired=stats["acquired"], intervals=row["cost"]["acquired"],
                attention=row["cost"]["attention"], last_fit=stats["last_fit"])


def choose(rows):
    usable = [r for r in rows if r["variant"] != 0 and r["operational"] and r["provenance_ok"]]
    if not usable:
        return dict(selected_variant=None, qualified=False, message="No operational repair nominee")
    preserving = [r for r in usable if r["generic"] >= .8]
    if preserving:
        selected = max(preserving, key=lambda r: (r["retained"], r["dock"], -r["seconds"]))
    else:
        selected = max(usable, key=lambda r: (r["generic"], r["retained"], r["dock"], -r["seconds"]))
    return dict(selected_variant=selected["variant"], qualified=bool(preserving),
                message=(f"{selected['label']} selected for two fresh development checks. "
                         + ("Generic retention target passed." if preserving else
                            "No repair passed generic retention; this is a flagged best-bet check.")))


def qualification(blocks, nominee):
    reasons = []
    if nominee is None or len(blocks) != 2:
        reasons.append("Two complete fresh blocks with a repair nominee are required")
    for index, block in enumerate(blocks):
        matches = [r for r in block["rows"] if r["variant"] == nominee]
        if len(matches) != 1:
            reasons.append(f"Block {index + 1}: missing nominee")
            continue
        row = matches[0]
        checks = dict(operational=row["operational"], provenance=row["provenance_ok"],
                      generic=row["generic"] >= .8, personalization=row["retained"] >= .6,
                      docking=row["dock"] >= .7, attention=row["attention"] <= 600)
        if index == 0:
            checks["nondefault_gain"] = row["retained"] - row["initial"] >= .2
        reasons.extend(f"Block {index + 1}: {key}" for key, ok in checks.items() if not ok)
    return dict(passed=not reasons, selected_variant=nominee, blocks=blocks, reasons=reasons,
                message=("A repair met practical development targets on both fresh blocks; review before confirmation."
                         if not reasons else "A repair did not establish a useful reference. " + "; ".join(reasons)),
                phase4=False, significance_claim=False)


def execute(c):
    from .a_teaching_diagnostics import run as diagnose
    c.operation_is("3A repair", "Verify immutable development inputs", 1)
    model, agents = inputs(c)
    warmup(c, model, agents)
    diagnose(c, agents.state, SOURCE)
    preflight(c, model, agents)
    banks = development_banks()
    rows = []
    order = np.random.default_rng(c.seed("a-teaching:condition-order")).permutation(len(CONDITIONS))
    for variant in map(int, order):
        c.guard()
        row = phase3_screen.history(c, model, agents, arm="A", variant=variant,
                                    tag=DEVELOPMENT_TAG, owner=OWNERS[0], banks=banks)
        measured = measure(c, DEVELOPMENT_TAG, variant, row)
        seal(c, f"a-teaching-development-{variant}", dict(rows=[measured]))
        rows.append(measured)
    rows.sort(key=lambda r: r["variant"])
    seal(c, "a-teaching-development", dict(rows=rows, owner=OWNERS[0]))
    selection = seal(c, "a-teaching-selection", choose(rows))
    print(selection["message"], flush=True)
    nominee = selection["selected_variant"]
    blocks = []
    if nominee is not None:
        for index, owner in enumerate(OWNERS):
            tag = f"a-teaching-validation-{index}"
            banks = protocol.panel(c, tag)
            verify_fresh_banks(banks)
            # Both methods use the same layout bank and named learner stream.
            # A0 is rerun here; old screening owners are never reused.
            pair = []
            for variant in ((0, nominee) if index == 0 else (nominee, 0)):
                c.guard()
                row = phase3_screen.history(c, model, agents, arm="A", variant=variant,
                                            tag=tag, owner=owner, banks=banks)
                measured = measure(c, tag, variant, row)
                pair.append(measured)
                seal(c, f"a-teaching-validation-{index}-{variant}", dict(owner=owner, rows=[measured]))
            blocks.append(seal(c, f"a-teaching-validation-{index}", dict(owner=owner, rows=pair)))
    verdict = seal(c, "a-teaching-verdict", qualification(blocks, nominee))
    return verdict["message"]


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "status", "stop", "report"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--clear-stop", action="store_true")
    cli.add_argument("--wait-for-panel", action="store_true")
    args = cli.parse_args()
    root = args.root.resolve()
    if args.action == "status":
        print(json.dumps(latest_status(root), indent=2))
        return
    if args.action == "stop":
        storage.write(root / "STOP", dict(requested_at=storage.now()))
        return
    if args.action == "report":
        from .a_teaching_report import publish
        print(publish(root, long_fit.NOTE))
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    if any(root == path or path in root.parents or root in path.parents for path in
           (SOURCE, incumbent_confirmation.ROOT, phase2_pilot.ROOT, campaign.ROOT)):
        cli.error("Use an independent output root")
    with storage.locked(root):
        if (root / "status.json").exists() and storage.read(root / "status.json")["state"] == "completed":
            cli.error("This development repair already completed")
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        def queued_stop(*_):
            storage.write(root / "STOP", dict(requested_at=storage.now()))
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, queued_stop)
        try:
            with reserve_after_panel(SOURCE, root, wait=args.wait_for_panel):
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                torch.use_deterministic_algorithms(True)
                torch.set_num_threads(2)
                if not torch.cuda.is_available():
                    raise campaign.Held("CUDA is required; no CPU fallback for the measured run")
                panel_hours = storage.read(SOURCE / "status.json")["elapsed_hours"]
                preceding = storage.read(phase2_pilot.ROOT / "status.json")["elapsed_hours"]
                recipe = replace(campaign.Recipe(), stage_hours=LIMIT_HOURS)
                c = Campaign(root, long_fit.NOTE, recipe, torch.device("cuda"), args.resume,
                             panel_hours=panel_hours, preceding_hours=preceding)
                try:
                    c.guard()
                    message = execute(c)
                except campaign.Paused as error:
                    c.status("paused", force=True, message=str(error))
                except Exception as error:
                    kind = "held" if isinstance(error, campaign.Held) else "error"
                    c.status(kind, force=True, message=str(error))
                    if kind == "error":
                        traceback.print_exc()
                        raise
                else:
                    c.status("completed", force=True, message=message)
        except (campaign.Paused, campaign.Held) as error:
            storage.write(root / "queue.json", dict(state="paused" if isinstance(error, campaign.Paused) else "held",
                          updated_at=storage.now(), message=str(error), process_id=os.getpid()))
            print(str(error), flush=True)


if __name__ == "__main__":
    main()
