"""Plan 24 development runner. Launch simulation only; no robot backend."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import time
import traceback

import numpy as np
import torch

from src.seeding import derive_component_seed
from . import foundation as visual
from . import storage


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "cache/numerical_experiment/picar/plan24/foundation-v1"
NOTEBOOK = PROJECT / "numerical_experiment/picar/PiCar-RL-Live.ipynb"
GIB = 2**30
RECIPE_VERSION = 1


@dataclass(frozen=True)
class Recipe:
    seed: int = 24002612
    width: int = 128
    height: int = 96
    pairs_per_shard: int = 4
    pilot_shards: int = 4
    training_shards: int = 64
    validation_shards: int = 8
    assessment_shards: int = 30
    updates: int = 4000
    batch: int = 32
    fit_checkpoint: int = 100
    min_free_gib: float = 75.
    cap_hours: float = 672.
    stage_hours: float = 60.
    smoke: bool = False

    @classmethod
    def for_smoke(cls):
        return cls(width=96, height=72, pairs_per_shard=1, pilot_shards=1,
                   training_shards=2, validation_shards=2, assessment_shards=2,
                   updates=2, batch=4, fit_checkpoint=1, min_free_gib=1., stage_hours=.25, smoke=True)


class Paused(Exception):
    pass


class Held(Exception):
    pass


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True).strip()


def sources():
    here = Path(__file__).parent
    files = [here / name for name in ("campaign.py", "foundation.py", "storage.py", "teacher.py")]
    files.extend((PROJECT / "src/robotics").glob("*.py"))
    files.append(PROJECT / "src/seeding.py")
    return {str(f.relative_to(PROJECT)): storage.digest(f) for f in sorted(files)}


class Campaign:
    def __init__(self, root, note, recipe, device, resume):
        self.root, self.note, self.recipe, self.device = root, note, recipe, device
        self.start = self.last_report = self.last_status = time.monotonic()
        self.status_file = root / "status.json"
        self.config_file = root / "config.json"
        environment = {"device": str(device), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                       "python": platform.python_version(),
                       "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
        contract = dict(schema=RECIPE_VERSION, recipe=asdict(recipe), sources=sources(), environment=environment)
        if self.config_file.exists():
            prior = storage.read(self.config_file)
            if not resume:
                raise RuntimeError("Run already exists; use --resume")
            if prior["contract"] != contract:
                raise RuntimeError("Code, device, or recipe changed; use a new versioned root")
        else:
            storage.write(self.config_file, {"contract": contract, "git": git("rev-parse", "HEAD"),
                                             "dirty": git("status", "--porcelain"), "created_at": storage.now()})
        previous = storage.read(self.status_file) if self.status_file.exists() else {}
        self.past_hours = float(previous.get("elapsed_hours", 0))
        self.events = storage.Events(root / "events.jsonl")
        self.events.emit("created", "lifecycle", "0", message="Versioned Plan 24 run created")
        self.phase, self.operation, self.done, self.total = "0", "Readiness", 0, 0
        self.rate_unit = "units"
        self.fresh_work = 0
        self.operation_started = self.start
        self.stop_signal = False
        self.last_warning = None
        self.log = os.environ.get("PLAN24_LOG")
        self.live_note = note
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.stop)

    def stop(self, *_):
        self.stop_signal = True

    def seed(self, name):
        return derive_component_seed(self.recipe.seed, f"plan24:{name}")

    def status(self, state="running", *, force=False, message=None):
        now = time.monotonic()
        if not force and now - self.last_status < 5.:
            return
        free = shutil.disk_usage(self.root).free / GIB
        vram = None
        if self.device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            vram = {"used_mib": round((total_bytes - free_bytes) / 2**20), "total_mib": total_bytes // 2**20}
        elapsed = self.past_hours + (now - self.start) / 3600
        pace = self.fresh_work / max(now - self.operation_started, 1e-6) if self.fresh_work else None
        value = dict(run_id=self.root.name, phase=self.phase, operation=self.operation, state=state,
                     status=state, updated_at=storage.now(), process_id=os.getpid(), elapsed_hours=elapsed,
                     cap_hours=self.recipe.cap_hours, stage_limit_hours=self.recipe.stage_hours,
                     done=self.done, total=self.total, next_job=self.operation, log=self.log,
                     free_gib=round(free, 1), device=str(self.device), vram=vram, message=message,
                     throughput=f"{pace:.2f} {self.rate_unit}/s" if pace else None,
                     forecast_hours=(self.total - self.done) / (pace * 3600)
                     if pace and state == "running" else None)
        storage.write(self.status_file, value)
        self.last_status = now
        if force or now - self.last_report >= 60:
            try:
                from .report import publish
                self.live_note = publish(self.root, self.live_note)
                self.last_warning = None
                if self.live_note != self.note:
                    storage.write(self.root / "notebook-location.json", {"path": str(self.live_note)})
            except Exception as error:
                warning = f"Notebook publication failed: {error}"
                if self.last_warning != warning:
                    self.events.emit(f"publisher:{time.time_ns()}", "warning", self.phase, severity="warning",
                                     message=warning, action="Retry publication; science log remains authoritative.")
                self.last_warning = warning
            self.last_report = now

    def guard(self):
        self.status()
        if self.stop_signal or (self.root / "STOP").exists():
            raise Paused("Stop requested; completed units and latest checkpoint retained")
        if self.past_hours + (time.monotonic() - self.start) / 3600 >= self.recipe.stage_hours:
            raise Held("Foundation allowance reached; review the run before spending more")
        if shutil.disk_usage(self.root).free / GIB < self.recipe.min_free_gib + .5:
            raise Held("Insufficient SSD headroom for another durable unit")

    def operation_is(self, phase, operation, total, *, rate_unit="shards"):
        self.phase, self.operation, self.done, self.total = phase, operation, 0, total
        self.operation_started, self.fresh_work, self.rate_unit = time.monotonic(), 0, rate_unit
        self.status(force=True)

    def emit_unit(self, key, summary):
        self.events.emit(key, "foundation", self.phase, **summary["event"])


TASKS = {"stop": ("near", "far"), "passage": ("left", "right")}


def _episode(c, task, split, pair, choice, *, policy=None):
    from .teacher import INSTRUCTIONS, episode

    if policy is not None:
        student = policy
        def policy(observation, instruction):
            if instruction != INSTRUCTIONS[choice]:
                raise ValueError("Unexpected foundation instruction")
            return student(observation, choice)
    return episode(task, c.seed(f"layout:{split}:{task}:{pair}"), choice,
                   size=(c.recipe.width, c.recipe.height), policy=policy,
                   mirrored=(pair // len(TASKS)) % 2 == 1,
                   family=1 if split == "assessment" else 0)


def _layout(c, task, split, pair):
    from .teacher import layout

    return layout(c.seed(f"layout:{split}:{task}:{pair}"), task,
                  mirrored=(pair // len(TASKS)) % 2 == 1, family=int(split == "assessment"))


def panel(c, split, shards, *, model=None, save_frames=False):
    from .teacher import admit_layout, geometry_rejections

    student = model is not None
    source = "student" if student else "teacher"
    results = []
    for shard in range(shards):
        c.guard()
        key = f"{source}-{split}-{shard:04d}"
        record = storage.sealed(c.root, key)
        if record is None:
            began = time.monotonic()
            labels, samples, admission = [], [], []
            with storage.unit(c.root, key) as pending:
                for offset in range(c.recipe.pairs_per_shard):
                    pair = shard * c.recipe.pairs_per_shard + offset
                    task = tuple(TASKS)[pair % len(TASKS)]
                    choices = TASKS[task]
                    scene = _layout(c, task, split, pair)
                    if student:
                        audit = admit_layout(scene, size=(c.recipe.width, c.recipe.height))
                        admission.append({"pair": pair, **asdict(audit), "allowed": audit.admitted})
                        if not audit.admitted and not c.recipe.smoke:
                            continue
                    else:
                        rejections = geometry_rejections(scene)
                        admission.append({"pair": pair, "layout": asdict(scene), "rejections": rejections})
                        if rejections and not c.recipe.smoke:
                            labels.extend(dict(choice=k, pair=pair, task=task, success=False, geometric_rejection=True,
                                               reason="; ".join(rejections), intervals=0) for k in choices)
                            continue
                    pair_samples, passed = [], True
                    for choice in choices:
                        c.guard()
                        policy = visual.make_policy(model, c.device) if student else None
                        result, rows = _episode(c, task, split, pair, choice, policy=policy)
                        labels.append({"choice": choice, "pair": pair, "task": task, **result})
                        passed &= bool(result["success"] and rows)
                        if save_frames:
                            pair_samples.append((choice, rows))
                    if passed:
                        samples.extend(pair_samples)
                wins = Counter(x["choice"] for x in labels if x["success"])
                trials = Counter(x["choice"] for x in labels)
                event = dict(split=split, source=source, successes={k: wins[k] for k in trials}, trials=dict(trials),
                             intervals=sum(x.get("intervals", 0) for x in labels),
                             active_seconds=time.monotonic() - began, stage="instructed_driving")
                record = {"event": event, "episodes": labels, "admission": admission}
                if samples:
                    for name, array in visual.pack(samples).items():
                        np.save(pending / f"{name}.npy", array, allow_pickle=False)
                    record["training_examples"] = sum(len(rows) for _, rows in samples)
                storage.write(pending / "summary.json", record)
            c.fresh_work += 1
            print(f"{key}: {sum(wins.values())}/{len(labels)} successes, {event['active_seconds']:.1f}s", flush=True)
        c.emit_unit(key, record)
        results.extend(record["episodes"])
        c.done = shard + 1
    return results


def rates(rows):
    return {choice: sum(bool(x["success"]) for x in rows if x["choice"] == choice)
            / sum(x["choice"] == choice for x in rows)
            for choice in visual.CHOICES if any(x["choice"] == choice for x in rows)}


def load_shards(root, split):
    shards = []
    for path in sorted((root / "units").glob(f"teacher-{split}-*")):
        record = storage.sealed(root, path.name, verify=True)
        if record.get("training_examples"):
            shards.append({key: np.load(path / f"{key}.npy", mmap_mode="r")
                           for key in ("rgb", "prior", "control", "choice", "first")})
    if not shards:
        raise Held(f"No usable demonstrations in {split}")
    return shards


def fit(c):
    key = "visual-fit"
    checkpoint = c.root / "fit-latest.pt"
    torch.manual_seed(c.seed("student-init"))
    model = visual.Student(width=c.recipe.width, height=c.recipe.height).to(c.device)
    finished = storage.sealed(c.root, key, verify=True)
    if finished:
        model.load_state_dict(torch.load(c.root / "units" / key / "best.pt", weights_only=True))
        return model.eval()
    train = load_shards(c.root, "training")
    valid = load_shards(c.root, "validation")
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    first, best, best_loss = 0, None, float("inf")
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=c.device, weights_only=True)
        model.load_state_dict(state["parameters"])
        opt.load_state_dict(state["optimizer"])
        first, best, best_loss = state["update"], state["best"], state["best_loss"]
        c.events.emit(f"fit-{first}", "fit", "1B", **state["event"])
    c.done = first
    loss_sum = 0.
    for update in range(first + 1, c.recipe.updates + 1):
        c.guard()
        rng = np.random.default_rng(c.seed(f"student-update:{update}"))
        arrays = train[int(rng.integers(len(train)))]
        chosen = rng.integers(0, len(arrays["first"]), c.recipe.batch)
        rgb, prior, choice, controls = visual.tensors(arrays, chosen, c.device)
        opt.zero_grad(set_to_none=True)
        loss = visual.imitation_loss(model(rgb, prior, choice), controls)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        loss_sum += float(loss.detach())
        c.done = update
        c.fresh_work += 1
        if update % c.recipe.fit_checkpoint and update != c.recipe.updates:
            continue
        with torch.no_grad():
            mean = []
            for arrays in valid:
                select = np.linspace(0, len(arrays["first"]) - 1, c.recipe.batch, dtype=int)
                rgb, prior, choice, controls = visual.tensors(arrays, select, c.device)
                mean.append(float(visual.imitation_loss(model(rgb, prior, choice), controls)))
            validation = float(np.mean(mean))
        if validation < best_loss:
            best_loss = validation
            best = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        event = {"update": update, "train_loss": loss_sum / min(update - first, c.recipe.fit_checkpoint),
                 "valid_loss": validation, "examples": sum(len(s["first"]) for s in train)}
        snapshot = {"update": update, "parameters": model.state_dict(), "optimizer": opt.state_dict(),
                    "best": best, "best_loss": best_loss, "event": event}
        with storage.atomic(checkpoint) as stream:
            torch.save(snapshot, stream)
        c.events.emit(f"fit-{update}", "fit", "1B", **event)
        print(f"fit {update}: train {event['train_loss']:.4f}, validation {validation:.4f}", flush=True)
        loss_sum = 0.
    with storage.unit(c.root, key) as pending:
        torch.save(best, pending / "best.pt")
        storage.write(pending / "summary.json", {"best_validation_loss": best_loss,
                                                "training_rows": sum(len(s["first"]) for s in train)})
    model.load_state_dict(best)
    return model.eval()


def execute(c):
    r = c.recipe
    c.operation_is("0", "Simulator and device smoke", 1)
    if c.device.type == "cuda":
        a = torch.ones(64, 64, device=c.device)
        assert float((a @ a).mean()) == 64.
        torch.cuda.synchronize()
    c.guard()
    c.operation_is("1A", "Privileged teacher: development feasibility", r.pilot_shards)
    pilot = panel(c, "pilot", r.pilot_shards)
    observed = rates(pilot)
    c.events.emit("teacher-pilot", "gate", "1A", rates=observed,
                  message=f"Teacher pilot success fractions: {observed}. Accelerated nominal layouts only.")
    if not r.smoke and (len(observed) != 4 or min(observed.values()) < .75):
        raise Held("Privileged teacher did not pass the nominal feasibility pilot")
    c.operation_is("1A", "Collect paired driving demonstrations", r.training_shards)
    panel(c, "training", r.training_shards, save_frames=True)
    c.operation_is("1A", "Collect disjoint validation demonstrations", r.validation_shards)
    panel(c, "validation", r.validation_shards, save_frames=True)
    c.operation_is("1B", "Fit four-frame visual student", r.updates, rate_unit="updates")
    model = fit(c)
    c.operation_is("1B", "Evaluate instructed student on untouched development layouts", r.assessment_shards)
    result = panel(c, "assessment", r.assessment_shards, model=model)
    observed = rates(result)
    c.events.emit("student-nominal", "gate", "1B", rates=observed,
                  message=f"Nominal shifted-family student success fractions: {observed}. Not a foundation qualification.")
    if not r.smoke:
        raise Held("Nominal development assessment complete; no personalization launched. "
                   "Qualification still needs expanded room families and delayed-action assessment.")


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "smoke", "status", "stop", "report"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--notebook", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--clear-stop", action="store_true")
    args = cli.parse_args(argv)
    smoke = args.action == "smoke"
    root = (args.root or (ROOT.with_name("smoke-" + args.device) if smoke else ROOT)).resolve()
    note = (args.notebook or (root / "smoke.ipynb" if smoke else NOTEBOOK)).resolve()
    if args.action == "status":
        import json
        print(json.dumps(storage.read(root / "status.json"), indent=2))
        return
    if args.action == "report":
        from .report import publish
        publish(root, note)
        return
    if args.action == "stop":
        if not root.is_dir():
            raise SystemExit("No campaign root")
        storage.write(root / "STOP", {"requested_at": storage.now()})
        return
    if args.clear_stop and not args.resume:
        cli.error("--clear-stop requires --resume")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with storage.locked(root):
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        c = Campaign(root, note, Recipe.for_smoke() if smoke else Recipe(), torch.device(args.device), args.resume)
        try:
            execute(c)
        except Paused as error:
            c.status("paused", force=True, message=str(error))
        except Held as error:
            c.events.emit(f"hold:{time.time_ns()}", "warning", c.phase, severity="hold", message=str(error),
                          needs_intervention=True)
            c.status("held", force=True, message=str(error))
        except Exception as error:
            traceback.print_exc()
            c.events.emit(f"error:{time.time_ns()}", "warning", c.phase, severity="error", message=str(error))
            c.status("error", force=True, message=str(error))
            raise
        else:
            c.status("completed", force=True, message="Development smoke completed")
