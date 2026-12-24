"""Immutable, post-campaign Plan 20 diagnostics; no training overrides persist.

Run after the campaign: python -m mnist_experiment.variance_governor_diagnostics
Use --resume for interrupted work, adding --clear-stop to clear a STOP file.
GPU execution requires a completed source campaign. Four source-paired states use 16 complete
fits and 128 independent correlated responses by default. Cumulative sidecar
work is capped at 300 seconds and shares Plan 20's ten-hour allowance. No data
are loaded or generated beyond the saved audit states and model pseudo-targets.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch

from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint
from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory.control import ResourceLimit, StopRequested, utc_now
from mnist_experiment.fisher_memory.learner import StopRequested as LearnerStop, _stop
from mnist_experiment.fisher_memory_grid_registration.runner import settings as fit_settings
from mnist_experiment.fisher_memory_regression.config import content_hash
from mnist_experiment.fisher_memory_regression.runtime import provenance, setup_torch
from mnist_experiment.fisher_memory_stm_capacity.config import Config, Recipe
from mnist_experiment.variance_governor import audit
from mnist_experiment.variance_governor.config import FAMILY, ROOT, REPO
from mnist_experiment.variance_governor.numerics import metric_values
from mnist_experiment.variance_governor.runtime import (
    RuntimeBudget, file_bytes, file_digest, peer_seconds, read_json, sources,
)


PROTOCOL = "plan20-supplementary-diagnostics-v1"
SCHEMA = 1
DEFAULT_ROOT = FAMILY / "supplementary_diagnostics_v1"
MAX_SECONDS = 300.


def _stable_mean(values):
    return values[:1] + (values - values[:1]).mean(0, keepdim=True)


def mean_comparison(actual, surrogate, jac_new, jac_replay):
    """Fisher-metric vector gap, including independent-mean sampling noise."""
    actual, surrogate = actual.double(), surrogate.double()
    if (actual.ndim != 2 or surrogate.ndim != 2 or len(actual) < 2
            or len(surrogate) < 2 or actual.shape[1] != surrogate.shape[1]
            or not torch.isfinite(actual).all() or not torch.isfinite(surrogate).all()):
        raise ValueError("finite matching motions and at least two draws per stream required")
    mean_a, mean_f = _stable_mean(actual), _stable_mean(surrogate)
    gap = float(metric_values(mean_a - mean_f, jac_new, jac_replay)[0])
    va = float(metric_values(actual - mean_a, jac_new, jac_replay).sum() / (len(actual)-1))
    vf = float(metric_values(surrogate - mean_f, jac_new, jac_replay).sum() / (len(surrogate)-1))
    floor = va / len(actual) + vf / len(surrogate)
    return dict(Qa=len(actual), Qf=len(surrogate), squared_vector_mean_gap=gap,
        actual_mean_squared_motion=float(metric_values(mean_a, jac_new, jac_replay)[0]),
        surrogate_mean_squared_motion=float(metric_values(mean_f, jac_new, jac_replay)[0]),
        actual_variance=va, surrogate_variance=vf, independent_mean_sampling_floor=floor,
        gap_minus_estimated_sampling_floor=gap-floor,
        interpretation="Conditional mean-response discrepancy, not true estimator bias. "
            "The observed squared gap includes independent Monte Carlo mean error; "
            "the floor is estimated and its subtraction may be negative.")


def accepted_diagnostics(objective, accepted, start, indices, ltm):
    """Evaluate the full objective at the actual accepted, possibly contracted state."""
    with torch.enable_grad():
        parameter = accepted.detach().clone().requires_grad_()
        value, _ = objective(parameter)
        gradient, = torch.autograd.grad(value, parameter)
    if not torch.isfinite(value) or not torch.isfinite(gradient).all():
        raise ValueError("nonfinite accepted-state objective or full gradient")
    indices = indices.to(device=accepted.device, dtype=torch.long)
    ltm = ltm.to(device=accepted.device, dtype=torch.long)
    active = torch.zeros(len(accepted), device=accepted.device, dtype=torch.bool)
    active[indices] = True
    is_ltm = torch.zeros_like(active)
    is_ltm[ltm] = True
    delta = (accepted - start.to(accepted)).double()

    def inf(values):
        return float(values.abs().max()) if values.numel() else 0.

    def movement(values):
        return dict(norm=float(values.norm()),
            rms=float(values.square().mean().sqrt()) if values.numel() else 0.,
            moved_coordinates=int(values.count_nonzero()))

    return dict(accepted_objective=float(value.detach()), full_gradient_inf_norm=inf(gradient),
        full_gradient_l2_norm=float(gradient.double().norm()),
        projected_gradient_inf_norm=inf(gradient[active]),
        inactive_gradient_inf_norm=inf(gradient[~active]),
        selected_count=int(active.sum()), total_update=movement(delta),
        ltm_update=movement(delta[is_ltm]), stm_update=movement(delta[~is_ltm]))


def supplement_snapshot(snapshot, *, draws=16, forecast_draws=128, safety=1.,
                        ceiling=None, check=lambda: None):
    """Scoped audit instrumentation. Not thread-safe; use an isolated process.

    Final states are captured from the audit's no-grad branch predictions,
    after Dense contraction. Objective closures are released branch by branch.
    The final main _motion_summary call supplies the actual displacements; its
    earlier small-mask calls are left untouched. All hooks restore on failure.
    """
    if snapshot.get("forecast_backend") != "correlated":
        raise ValueError("supplementary diagnostics require the correlated source audit")
    state = dict(measurement=None, surrogate=None, actual=None, active=None, branches=[])
    originals = dict(forecast=audit.forecast, response=audit.response_from_measurement,
        solve=audit.reduced_solve, summary=audit._motion_summary,
        prediction=audit.capacitymodel.flat_prediction)

    def forecast(*args, **kwargs):
        result = originals["forecast"](*args, **kwargs)
        state["measurement"] = result
        return result

    def response(*args, **kwargs):
        kwargs = dict(kwargs, keep_responses=True)
        result = originals["response"](*args, **kwargs)
        if len(result["responses"]) != 1:
            raise ValueError("audit cheap-response hook expected exactly one selected cap")
        state["surrogate"] = result["responses"][0].detach().clone()
        return result

    def solve(start, objective, cfg, indices, check_stop=None):
        _stop(check)
        accepted, diagnostics = originals["solve"](start, objective, cfg, indices, check_stop)
        state["active"] = dict(objective=objective, start=start.detach().clone(),
                               indices=indices.detach().clone(), done=False)
        return accepted, diagnostics

    def prediction(model, layout, parameter, x):
        branch = state["active"]
        if branch is not None and not branch["done"] and not torch.is_grad_enabled():
            _stop(check)
            # This is the first direct prediction after the branch's accepted
            # state, including any Dense halving, has been chosen.
            branch["done"] = True
            ltm, _ = audit.capacitymodel.memory_indices(layout)
            diagnostics = accepted_diagnostics(branch["objective"], parameter,
                branch["start"], branch["indices"], ltm)
            diagnostics["_motion"] = (parameter - branch["start"].to(parameter)).detach().double().clone()
            state["branches"].append(diagnostics)
            branch["objective"] = None
        return originals["prediction"](model, layout, parameter, x)

    def summary(motions, jac_new, jac_replay):
        if len(state["branches"]) == draws and state["actual"] is None:
            captured = torch.stack([branch.pop("_motion") for branch in state["branches"]])
            if captured.shape != motions.shape or not torch.equal(captured, motions):
                raise ValueError("captured post-contraction states differ from final audit motions")
            state["actual"] = motions.detach().double().clone()
        return originals["summary"](motions, jac_new, jac_replay)

    with ExitStack() as stack:
        for name, function in (("forecast", forecast), ("response_from_measurement", response),
                               ("reduced_solve", solve), ("_motion_summary", summary)):
            stack.enter_context(patch.object(audit, name, function))
        stack.enter_context(patch.object(audit.capacitymodel, "flat_prediction", prediction))
        variance_audit = audit.run_snapshot(snapshot, draws=draws, forecast_draws=forecast_draws,
                                          safety=safety, ceiling=ceiling, check=check)
    if state["actual"] is None or state["surrogate"] is None:
        raise ValueError("frozen audit hooks did not observe the expected final states/responses")
    if variance_audit["seeds"]["forecast"] == variance_audit["seeds"]["complete_fits"]:
        raise ValueError("independent mean sampling floor requires independently seeded streams")
    measurement = state["measurement"]
    alpha = 1.
    if variance_audit["policy"] == "Dense":
        full_variance = measurement["variances"][-1]
        if full_variance > 0:
            alpha = min(1., math.sqrt(variance_audit["ceiling"] / (safety*full_variance)))
    comparison = mean_comparison(state["actual"], alpha*state["surrogate"],
                                measurement["jac_new"], measurement["jac_replay"])
    result = dict(schema_version=SCHEMA, protocol=PROTOCOL, variance_audit=variance_audit,
        accepted_state_diagnostics=state["branches"], mean_response=comparison,
        surrogate_alpha=alpha,
        dense_scope="Surrogate uses the pre-target alpha; actual states include branch-specific halving.",
        unavailable=dict(secondary_cohort_time_series="Unavailable; not reconstructed.",
                         true_estimator_bias="Not identified."))
    json.dumps(result, allow_nan=False)
    return result


def _sealed_unit(root, unit, *, verify=False, check=lambda: None):
    identity = artifacts._identity(root)
    record = artifacts._unit_record(root, unit, identity["identity_hash"], {}, check, verify=verify)
    if record["completion"] is None:
        raise ValueError(f"source unit is incomplete: {unit}")
    return record


def source_plan(source_root):
    """Read only the immutable B0 snapshot/audit identities; no checkpoint writes."""
    root = Path(source_root).resolve()
    identity = artifacts._identity(root)
    candidates = list((root/"units").glob("B--*trajectory-development--grid-0000*"))
    if len(candidates) != 1:
        raise ValueError("source root must contain exactly one saved B0 development trajectory")
    unit = candidates[0].name
    record = _sealed_unit(root, unit)
    pointer = read_json(record["path"]/"latest.json")["current"]
    cases = []
    for name in ("decision-audit-0", "decision-audit-1", "decision-audit-2", "decision-audit-dense"):
        audit_record = _sealed_unit(root, name)
        saved = read_json(audit_record["path"]/"result.json")
        cases.append(dict(name=name.removeprefix("decision-"), audit_unit=name,
            audit_seal=audit_record["completion"]["seal_hash"], audit=saved))
    return dict(source_root=str(root), source_identity=identity["identity_hash"],
        source_unit=unit, source_unit_seal=record["completion"]["seal_hash"],
        checkpoint_sha256=pointer["sha256"], checkpoint_file=pointer["file"], cases=cases)


def run_cases(store, plan, cfg, *, device, draws, forecast_draws, check=lambda: None):
    """Resume at whole-audit boundaries; never rerun or amend completed units."""
    results, original = [], None
    for index, case in enumerate(plan["cases"]):
        _stop(check)
        unit = case["name"]
        metadata = dict(kind="plan20_supplementary_diagnostics", schema_version=SCHEMA,
            source_identity=plan["source_identity"], source_unit=plan["source_unit"],
            source_unit_seal=plan["source_unit_seal"], source_audit=case["audit_unit"],
            source_audit_seal=case["audit_seal"], checkpoint_sha256=plan["checkpoint_sha256"],
            n=case["audit"]["n"], step=case["audit"]["step"], Qa=draws, Qf=forecast_draws)
        store.begin(unit, metadata)
        if store.is_complete(unit):
            results.append(read_json(store.unit_path(unit)/"result.json"))
            continue
        root = Path(plan["source_root"])
        _sealed_unit(root, case["audit_unit"], verify=True, check=check)
        if original is None:
            _sealed_unit(root, plan["source_unit"], verify=True, check=check)
            original = load_checkpoint(root, plan["source_unit"])
            setup_torch(replace(cfg, device=device))
        snapshots = original["snapshots"]
        positions = sorted(set((0, len(snapshots)//2, len(snapshots)-1)))
        if len(positions) != 3 or snapshots[positions[0]]["n"] != 1 or snapshots[positions[-1]]["n"] != 100:
            raise ValueError("expected the original early/middle/final B0 audit snapshots")
        position = positions[min(index, 2)]
        snapshot, saved = snapshots[position], case["audit"]
        if snapshot["n"] != saved["n"] or snapshot["step"] != saved["step"]:
            raise ValueError("source audit is not paired with the selected saved B0 snapshot")
        recipe = Recipe.from_mapping(snapshot["recipe"])
        snapshot = dict(snapshot, settings=asdict(fit_settings(cfg, recipe)), policy=saved["policy"],
            forecast_backend=saved["forecast_backend"], selection_draws=saved["selection_draws"],
            objective_seed=saved["seeds"]["objective"])
        snapshot = {key: value.detach().to(device) if key in
            ("theta", "new_x", "new_y", "replay_x", "replay_y", "ages") else value
            for key, value in snapshot.items()}
        result = supplement_snapshot(snapshot, draws=draws, forecast_draws=forecast_draws,
                                     safety=saved["safety"], ceiling=saved["ceiling"], check=check)
        replayed = result["variance_audit"]
        if replayed["selected_cap"] != saved["selected_cap"] or replayed["seeds"] != saved["seeds"]:
            raise ValueError("source audit selection or named streams changed")
        result.update(source=metadata, snapshot_index=position,
            original_variance_audit=saved,
            timing_scope="Supplementary audit wall time includes additional accepted-state gradient evaluations.")
        store.write_json(unit, "result.json", result)
        store.complete(unit)
        results.append(result)
    if not store.is_complete("summary"):
        store.begin("summary", dict(kind="plan20_supplementary_summary", schema_version=SCHEMA))
        store.write_json("summary", "result.json", dict(protocol=PROTOCOL, completed_cases=len(results),
            cases=[case["name"] for case in plan["cases"]], Qa=draws, Qf=forecast_draws,
            note="Conditional diagnostics only; true bias and secondary cohort time series remain unavailable."))
        store.complete("summary")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--forecast-draws", type=int, default=128)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    args = parser.parse_args(argv)
    if args.clear_stop and not args.resume:
        parser.error("--clear-stop requires --resume")
    if (args.draws < 2 or args.forecast_draws < 2 or not math.isfinite(args.max_seconds)
            or not 0 < args.max_seconds <= MAX_SECONDS):
        parser.error("at least two draws per stream and 0 < max-seconds <= 300 required")
    args.root, args.source_root = args.root.resolve(), args.source_root.resolve()
    if args.root.parent != FAMILY.resolve() or args.root == args.source_root:
        parser.error("sidecar root must be an independent direct child of the Plan 20 family")
    if args.device == "cuda":
        status_path = args.source_root/"status.json"
        status = read_json(status_path) if status_path.is_file() else {}
        if status.get("status") != "completed" or not (args.source_root/"study_completed.json").is_file():
            parser.error("GPU diagnostics require completed source campaign status and study_completed.json")
    started = time.monotonic()
    plan = source_plan(args.source_root)
    cfg = Config.from_mapping(read_json(args.source_root/"resolved_config.json"))
    code = sources()
    source_identity = artifacts._identity(args.source_root)["identity"]
    if source_identity.get("config_hash") != cfg.scientific_hash:
        raise ValueError("source resolved configuration no longer matches its immutable identity")
    if source_identity.get("source_hash") != content_hash(code):
        raise ValueError("frozen scientific sources differ from the saved source run")
    sidecar = Path(__file__).resolve()
    identity = dict(protocol=PROTOCOL, allocation_family="plan20", role="supplementary_diagnostics",
        schema_version=SCHEMA, source_plan=plan, scientific_sources=code,
        diagnostic_source={str(sidecar.relative_to(REPO)): file_digest(sidecar)},
        device=args.device, Qa=args.draws, Qf=args.forecast_draws, max_seconds=args.max_seconds)
    other = peer_seconds(args.root)
    limit = min(args.max_seconds, max(0., 36000-other))
    with artifacts.Store(args.root, identity, resume=args.resume, clear_stop=args.clear_stop, max_active_seconds=limit,
            max_wall_seconds=args.max_seconds, max_bytes=100_000_000_000,
            free_reserve_bytes=10_000_000_000, external_bytes=file_bytes(FAMILY, exclude=args.root)) as store:
        store.control.restore_active_seconds(store.control.active_seconds + time.monotonic()-started)
        budget = RuntimeBudget(store, other_seconds=other, allocation_seconds=36000.)
        try:
            budget.check()
            if not (store.root/"provenance.json").exists():
                setup_torch(replace(cfg, device=args.device))
                details = provenance(replace(cfg, device=args.device), {})
                details.update(protocol=PROTOCOL, schema_version=SCHEMA,
                    scientific_sources=code, diagnostic_source=identity["diagnostic_source"],
                    source_identity=plan["source_identity"], start_time=utc_now())
                store.write_json(None, "provenance.json", details)
            with store.control.signal_handlers():
                results = run_cases(store, plan, cfg, device=args.device, draws=args.draws,
                                    forecast_draws=args.forecast_draws, check=budget.check)
            print(json.dumps(dict(status="completed", cases=len(results), root=str(args.root),
                                  sidecar_seconds=store.control.active_seconds)), flush=True)
        except (ResourceLimit, StopRequested, LearnerStop) as error:
            print(json.dumps(dict(status="incomplete", reason=str(error), resume=True)), flush=True)
            return 2
        finally:
            budget.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
