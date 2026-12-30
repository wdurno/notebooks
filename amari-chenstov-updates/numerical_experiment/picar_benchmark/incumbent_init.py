"""Phase 1 readiness gate: fit the incumbent and verify a deployable restore."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from numerical_experiment.picar_head_awac.learner import batch
from . import campaign, generic, incumbent, readiness, repair, storage, teacher, timing_campaign


def collect(c, model, split, count):
    c.operation_is("1", f"Collect {split} critic transitions", count, rate_unit="transitions")
    records = []
    for i in range(count):
        c.guard()
        key = f"init-data-{split}-{i:04d}"
        directory = c.root / "units" / key
        sealed = storage.sealed(c.root, key, verify=True)
        if sealed is None:
            scene = timing_campaign.layout_record(c, "incumbent-" + split,
                                                   ("stop", "passage")[(i // 2) % 2],
                                                   i // 2, qualification=False)
            choice = teacher.CONVENTIONS[scene.task][i % 2]
            profile = "nominal" if (i // 4) % 2 == 0 else "jitter"
            data = incumbent.foundation_episode(model, c.device, scene, choice, profile,
                                                   np.random.default_rng(c.seed(f"critic:{split}:{i}")))
            sealed = dict(seed=scene.seed, choice=choice, profile=profile, n=len(data))
            with storage.unit(c.root, key) as pending:
                torch.save(data, pending / "records.pt")
                storage.write(pending / "summary.json", sealed)
            c.fresh_work += len(data)
        records.extend(torch.load(directory / "records.pt", weights_only=True, map_location="cpu"))
        c.done = min(count, len(records))
        if c.done == count:
            return records[:count]
    raise campaign.Held(f"Not enough usable {split} observations for the incumbent")


@torch.no_grad()
def return_mse(learner, rows):
    data = batch(rows, learner.device)
    q = learner.coordinates.predict(learner.vector, data["feature"], data["action"])
    return float(((q["q1"].lerp(q["q2"], .5) - data["return"]) ** 2).mean())


def fit(c, learner, rows, valid, *, smoke):
    key = "initialized-critics"
    kept = storage.sealed(c.root, key, verify=True)
    if kept is not None:
        learner.load_state_dict(torch.load(c.root / "units" / key / "state.pt", weights_only=True))
        return kept
    updates = 8 if smoke else 1600
    c.operation_is("1", "Fit incumbent critics; actor residual held at zero", updates, rate_unit="updates")
    checkpoint = c.root / "active-critics.pt"
    before = return_mse(learner, valid)
    first, opt = 0, None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        learner.load_state_dict(state["learner"])
        first, opt, before = state["step"], state["opt"], state["before"]
    def save(step, opt_state, loss):
        c.fresh_work += step - c.done
        c.done = step
        with storage.atomic(checkpoint) as file:
            torch.save(dict(learner=learner.state_dict(), step=step, opt=opt_state, before=before), file)
        c.events.emit(f"critic-fit-{step}", "fit", "1", update=step, train_loss=loss,
                      valid_loss=return_mse(learner, valid))
    incumbent.fit_critics(learner, rows, updates, lambda step: c.seed(f"incumbent:critic:{step}"),
                          check=c.guard, first=first, optimizer_state=opt, save=save)
    after = return_mse(learner, valid)
    receipt = dict(before_mse=before, after_mse=after, train=len(rows), validation=len(valid))
    with storage.unit(c.root, key) as pending:
        torch.save(learner.state_dict(), pending / "state.pt")
        storage.write(pending / "summary.json", receipt)
    print(f"Critic validation MSE, fixed observed-return target: {before:.5g} -> {after:.5g}", flush=True)
    return receipt


def archive(c, learner, rows, validate):
    key = "incumbent-initialized"
    kept = storage.sealed(c.root, key, verify=True)
    if kept is not None:
        return kept
    c.operation_is("1", "Initialize equal-weight Fisher archive; no online forgetting", len(rows),
                   rate_unit="transitions")
    checkpoint = c.root / "active-archive.pt"
    first = 0
    if checkpoint.exists():
        prior = torch.load(checkpoint, weights_only=True, map_location="cpu")
        learner.load_state_dict(prior["learner"])
        c.done = first = prior["n"]
    for i in range(first, len(rows), 32):
        c.guard()
        group = rows[i:i + 32]
        incumbent.archive_chunk(learner, group, i)
        c.fresh_work += len(group)
        c.done = i + len(group)
        with storage.atomic(checkpoint) as file:
            torch.save(dict(n=c.done, learner=learner.state_dict()), file)
    report = incumbent.diagnostics(learner, validate)
    if (report["probe_penalty"] <= 0 or report["fisher_trace"] <= 0 or report["retired"] != 0):
        raise campaign.Held("The initial Fisher estimate failed its mass or EWC response check")
    with storage.unit(c.root, key) as pending:
        torch.save(learner.state_dict(), pending / "state.pt")
        storage.write(pending / "summary.json", {**report, "initialization_transitions": len(rows)})
    print(f"Initial Fisher trace {report['fisher_trace']:.6g}; probe penalty {report['probe_penalty']:.6g}", flush=True)
    return report


def restore(c):
    directory = c.root / "units/incumbent-initialized"
    if storage.sealed(c.root, "incumbent-initialized", verify=True) is None:
        raise RuntimeError("Need the sealed incumbent")
    state = torch.load(directory / "state.pt", map_location="cpu", weights_only=True)
    clone = incumbent.create(c.seed("incumbent:init"), c.device)
    clone.load_state_dict(state)
    if not torch.equal(clone.vector.cpu(), state["vector"]):
        raise RuntimeError("Restored incumbent weights differ")
    if clone.retired != 0 or clone.version != 0:
        raise RuntimeError("Unexpected online observations in the initial incumbent")
    return clone


def execute(c, *, smoke):
    if not smoke and storage.sealed(readiness.ROOT, "generic-qualified", verify=True) is None:
        raise campaign.Held("Generic-cue gate has not passed; incumbent and teaching are not dispatched")
    qualified = storage.sealed(timing_campaign.ROOT, "timing-qualified", verify=True)
    path = Path(qualified["selected"])
    if storage.digest(path) != qualified["sha256"]:
        raise RuntimeError("Qualified model bytes changed")
    model = repair.load_model(path, c.device)
    learner = incumbent.create(c.seed("incumbent:init"), c.device)
    train, validation = (64, 32) if smoke else (2400, 448)
    rows = collect(c, model, "train", train)
    valid = collect(c, model, "validation", validation)
    fitted = fit(c, learner, rows, valid, smoke=smoke)
    if not smoke and fitted["after_mse"] > 1.20 * fitted["before_mse"]:
        raise campaign.Held("Critic fit degraded held-out observed-return error by more than 20%")
    report = archive(c, learner, rows, valid)
    clone = restore(c)
    shapes = clone.coordinates.inventory()
    c.events.emit("incumbent-numerics", "gate", "1",
                  message=f"Incumbent archive sealed and restored: trace {report['fisher_trace']:.4g}; "
                          f"nonzero EWC probe {report['probe_penalty']:.4g}.",
                  critic=fitted, trainable=sum(s["count"] for s in shapes))
    prior_panel = storage.sealed(readiness.ROOT, "bank-generic-qualification", verify=True) if not smoke else None
    if prior_panel is None:
        if not smoke:
            raise RuntimeError("Generic verification layouts are absent")
        panel = timing_campaign.bank(c, "restore-smoke", 1, qualification=True)
    else:
        panel = [teacher.Layout(**row) for row in prior_panel["accepted"]]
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
    results = readiness.evaluate(c, model, panel, "restored-incumbent", factory=factory)
    if not smoke and not readiness.passed(results):
        raise campaign.Held("Restored incumbent did not retain generic cue competence")
    if storage.sealed(c.root, "incumbent-ready") is None:
        with storage.unit(c.root, "incumbent-ready") as pending:
            storage.write(pending / "summary.json", dict(results=results, numerics=report, model=str(path),
                          model_sha256=qualified["sha256"], record_semantics="causal RGB progress proxy"))
    c.events.emit("incumbent-ready", "gate", "1",
                  message="Incumbent restores the generic-cue policy; numerical gates passed.")
    return path
