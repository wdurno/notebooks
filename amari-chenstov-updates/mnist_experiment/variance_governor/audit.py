"""Read-only, bounded conditional Gaussian audits of saved Plan 20 states.

The variability here conditions on the saved inputs and history. It is not
tracking error or evidence of physical target noise. Predictive units sum all
54 outputs and average grids; V/2 is the local centered-noise KL contribution.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import time

import torch

from mnist_experiment.fisher_memory.learner import StopRequested, _fisher_matrix, _settings
from mnist_experiment.fisher_memory_grid_registration.learner import prepare_objective
from mnist_experiment.fisher_memory_grid_registration.runner import settings as recipe_settings
from mnist_experiment.fisher_memory_regression.config import Recipe
from mnist_experiment.fisher_memory_regression.runtime import synchronize
from mnist_experiment.fisher_memory_stm_capacity import model as capacitymodel
from mnist_experiment.fisher_memory_stm_capacity.run import bindings

from .config import CAPS, component_seed
from .learner import reduced_solve
from .numerics import choose_cap, forecast, metric_values, response_draws, stable_mask, response_from_measurement


AUDIT_SCHEMA_VERSION = 1
AUDIT_VERSION = "conditional_gaussian_complete_fit_v1"
MAX_CORRELATED_CAP = 32


def _check(callback):
    if callback():
        raise StopRequested("stop requested during read-only variance audit")


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _snapshot_settings(snapshot):
    if "settings" in snapshot:
        return _settings(snapshot["settings"])
    cfg = snapshot.get("cfg", snapshot.get("config"))
    recipe = snapshot.get("recipe")
    if cfg is None or recipe is None:
        raise ValueError("audit snapshot requires settings, or cfg and recipe")
    if isinstance(cfg, Mapping):
        from .config import Config
        cfg = Config.from_mapping(cfg)
    if isinstance(recipe, Mapping):
        recipe = Recipe.from_mapping(recipe)
    return _settings(recipe_settings(cfg, recipe))


def _motion_summary(motions, jac_new, jac_replay):
    mean = motions.mean(0, keepdim=True)
    centered = motions - mean
    variance = float(metric_values(centered, jac_new, jac_replay).sum() / (len(motions) - 1))
    mean_motion = float(metric_values(mean, jac_new, jac_replay)[0])
    incoming = float(metric_values(centered, jac_new, jac_replay[:0]).sum() / (len(motions) - 1))
    replay = (float(metric_values(centered, jac_replay, jac_replay[:0]).sum()
                    / (len(motions) - 1)) if len(jac_replay) else None)
    return dict(variance=variance, mean_motion=mean_motion,
                incoming_variance=incoming, replay_variance=replay)


def _prediction_summary(predictions, baseline):
    predictions = torch.stack(predictions).double()
    shifted = predictions - predictions[0]
    mean_offset = shifted.mean(0)
    mean_motion = predictions[0] - baseline.double() + mean_offset
    return dict(variance=float((shifted - mean_offset).square().sum()
                               / (4 * baseline.shape[0] * (len(predictions) - 1))),
                mean_motion=float(mean_motion.square().sum()
                                  / (4 * baseline.shape[0])))


def _principal_curvature(measurement, archive, ltm, selected, cfg):
    jn = measurement["jac_new"][:, :, selected]
    jr = measurement["jac_replay"][:, :, selected]
    weight = .5 if len(jr) else 1.
    block = weight * torch.einsum("noi,noj->ij", jn, jn) / (4 * len(jn))
    if len(jr):
        block += .5 * torch.einsum("noi,noj->ij", jr, jr) / (4 * len(jr))
    positions = selected.new_full((len(measurement["h"]),), -1)
    positions[ltm] = torch.arange(len(ltm), device=selected.device)
    local = positions[selected]
    take = torch.where(local >= 0)[0]
    omega = (1 - cfg.pi) / cfg.pi
    block[take[:, None], take[None, :]] += omega * archive[local[take]][:, local[take]]
    block.diagonal().add_(omega * measurement["kappa"])
    block = (block + block.mT) / 2
    # Audit-only numerical damping makes a singular correlated proxy solvable.
    # It is reported separately and never changes the real training objective.
    block.diagonal().add_(measurement["numerical_floor"])
    return block


def _small_mask_audit(measurement, archive, ltm, cfg, cap, draws, seed, check):
    """Principal Cholesky solves, never a masked full inverse or dense p-square H."""
    jn, jr = measurement["jac_new"], measurement["jac_replay"]
    h, history = measurement["h"], measurement["history_gradient"]
    observed = measurement["order"][:cap]
    if cap == 0:
        return dict(cap=0, analytic_fixed_variance=0., mc_fixed_variance=0.,
                    diagonal_variance=0., correlated_variance=0.,
                    correlated_mean_motion=0., max_solve_relative_residual=0.,
                    numerical_damping=measurement["numerical_floor"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((draws, len(jn), jn.shape[1]), generator=generator,
                        dtype=torch.float64).to(h.device)
    weight = .5 if len(jr) else 1.
    gradients = -weight * torch.einsum("qno,nop->qp", noise, jn) / (2 * len(jn))
    fixed_block = _principal_curvature(measurement, archive, ltm, observed, cfg)
    fixed_chol = torch.linalg.cholesky(fixed_block)
    rows = jn[:, :, observed].reshape(-1, cap)
    gradient_covariance = weight**2 * rows.mT @ rows / (4 * len(jn)**2)
    left = torch.cholesky_solve(gradient_covariance, fixed_chol)
    covariance = torch.cholesky_solve(left.mT, fixed_chol).mT
    metric = rows.mT @ rows / (4 * len(jn))
    if len(jr):
        old_rows = jr[:, :, observed].reshape(-1, cap)
        metric = .5 * (metric + old_rows.mT @ old_rows / (4 * len(jr)))
    analytic = float((metric * covariance.mT).sum())
    fixed = torch.zeros_like(gradients)
    fixed[:, observed] = -torch.cholesky_solve(
        (gradients + history)[:, observed].mT, fixed_chol).mT
    correlated, diagonal = torch.zeros_like(gradients), torch.zeros_like(gradients)
    max_residual = 0.
    for index, gradient in enumerate(gradients):
        check()
        selected = stable_mask(gradient.square() / h, cap)
        block = _principal_curvature(measurement, archive, ltm, selected, cfg)
        chol = torch.linalg.cholesky(block)
        rhs = -(history + gradient)[selected]
        solution = torch.cholesky_solve(rhs[:, None], chol)[:, 0]
        residual = float((block @ solution - rhs).norm() / rhs.norm().clamp_min(1e-30))
        max_residual = max(max_residual, residual)
        if not math.isfinite(residual) or residual > 1e-7:
            raise ValueError("correlated audit solve failed its residual check")
        correlated[index, selected] = solution
        diagonal[index, selected] = rhs / h[selected]
    return dict(cap=cap, analytic_fixed_variance=analytic,
                mc_fixed_variance=_motion_summary(fixed, jn, jr)["variance"],
                diagonal_variance=_motion_summary(diagonal, jn, jr)["variance"],
                correlated_variance=_motion_summary(correlated, jn, jr)["variance"],
                correlated_mean_motion=_motion_summary(correlated, jn, jr)["mean_motion"],
                max_solve_relative_residual=max_residual,
                numerical_damping=measurement["numerical_floor"])


def run_snapshot(snapshot, *, draws=16, forecast_draws=128, safety=1., ceiling=None,
                 check=lambda: None):
    """Audit one immutable pre-fit state without I/O, data loading, or commits.

    Required keys: theta, new_x/y, replay_x/y, ages, fisher (or fisher_L),
    anchor (or anchor_L), seed, and settings (FitSettings or its mapping).
    Alternatively provide cfg and recipe. Optional layout metadata is checked;
    objective_seed preserves training probes, and selection_draws defaults to
    32. A/B are all-open; C/D use a cap chosen before the independent audit
    targets. Optional development_x is a fixed, label-free reserved input panel.
    ``check`` can raise or return True to cancel; no result is returned midway.
    """
    for value, name in ((draws, "draws"), (forecast_draws, "forecast_draws")):
        if type(value) is not int or value < 2:
            raise ValueError(f"{name} must be an integer >= 2")
    if not math.isfinite(safety) or safety < 1:
        raise ValueError("audit safety must be finite and >= 1")
    seed = snapshot["seed"]
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("audit seed must be an integer in [0, 2**63)")
    started = time.perf_counter()
    callback = lambda: _check(check)
    callback()
    cfg = _snapshot_settings(snapshot)
    if cfg.replay_weight != .5:
        raise ValueError("Plan 20 audits require the frozen replay weight .5")
    theta = snapshot["theta"].detach().clone()
    if (theta.ndim != 1 or theta.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(theta).all()):
        raise ValueError("audit theta must be a finite floating parameter vector")
    objective_seed = snapshot.get("objective_seed", seed)
    seeds = {name: component_seed(seed, "audit_" + name)
             for name in ("selection", "forecast", "complete_fits", "correlated")}
    seeds["objective"] = objective_seed
    data = {key: snapshot[key].detach().to(theta).clone()
            for key in ("new_x", "new_y", "replay_x", "replay_y", "ages")}
    fisher = snapshot.get("fisher", snapshot.get("fisher_L"))
    anchor = snapshot.get("anchor", snapshot.get("anchor_L"))
    if fisher is None or anchor is None:
        raise ValueError("audit snapshot needs Fisher and anchor")
    condition = snapshot.get("condition", "fd_replay_ewc" if cfg.lambda_f else "replay_ewc")
    ceiling = snapshot.get("ceiling") if ceiling is None else ceiling
    policy = snapshot.get("policy", "D" if ceiling is not None else "B")
    if policy not in {"A", "B", "C", "D", "Dense"}:
        raise ValueError("standalone complete-fit audit supports A/B/C/D/Dense")
    if policy in {"C", "D", "Dense"} and ceiling is None:
        raise ValueError("governed audit needs a frozen variance ceiling")
    selection_draws = snapshot.get("selection_draws", 32)
    if type(selection_draws) is not int or selection_draws < 2:
        raise ValueError("selection_draws must be an integer >= 2")
    with capacitymodel.use_chart("head_r1"), bindings():
        model, layout = capacitymodel.build_model(
            0, device=theta.device, dtype=theta.dtype, stm_config="head_r1")
        if theta.numel() != layout.total_numel:
            raise ValueError("audit snapshot does not match the head_r1 parameter chart")
        metadata = snapshot.get("layout", snapshot.get("parameter_layout"))
        if metadata is not None:
            layout.assert_metadata(metadata)
        args = (model, layout, theta, data["new_x"], data["new_y"],
                data["replay_x"], data["replay_y"], data["ages"], fisher, anchor,
                condition, cfg, objective_seed, callback)
        objective, objective_metadata = prepare_objective(*args)
        caps = tuple(sorted(set((*[k for k in CAPS if k <= len(theta)], len(theta)))))
        selection = forecast(model, layout, theta, data["new_x"], data["new_y"],
            data["replay_x"], data["replay_y"], fisher, cfg, objective,
            seeds["selection"], caps, draws=selection_draws, check=callback,
            backend=snapshot.get("forecast_backend","diagonal"))
        index = choose_cap(selection, ceiling, safety) if policy in {"C", "D"} else len(caps) - 1
        cap = selection["caps"][index]
        alpha = (min(1.,math.sqrt(ceiling/(safety*selection["variances"][-1])))
                 if policy=="Dense" and selection["variances"][-1]>0 else 1.)
        ltm, _ = capacitymodel.memory_indices(layout)
        cheap = response_from_measurement(selection,fisher,ltm,cfg,[cap],forecast_draws,
                                         seeds["forecast"],check=callback)
        correlated = _small_mask_audit(selection, _fisher_matrix(fisher, device=theta.device),
            ltm.to(theta.device), cfg, min(cap, MAX_CORRELATED_CAP), forecast_draws,
            seeds["correlated"], callback)
        forecast_seconds = time.perf_counter() - started
        with torch.no_grad():
            new_baseline = capacitymodel.flat_prediction(model, layout, theta, data["new_x"])
            old_baseline = (capacitymodel.flat_prediction(model, layout, theta, data["replay_x"])
                            if len(data["replay_x"]) else None)
        development_x = snapshot.get("development_x")
        development_baseline = None
        if development_x is not None:
            development_x = development_x.detach().to(theta).clone()
            with torch.no_grad():
                development_baseline = capacitymodel.flat_prediction(model, layout, theta, development_x)
        generator = torch.Generator(device="cpu").manual_seed(seeds["complete_fits"])
        motions, new_predictions, old_predictions, development_predictions, fits = [], [], [], [], []
        fit_started = time.perf_counter()
        for _ in range(draws):
            callback()
            noise = torch.randn(new_baseline.shape, generator=generator, dtype=torch.float64).to(theta.device)
            target = (new_baseline.double() + 2 * noise).to(theta.dtype)
            incoming_weight = .5 if len(data["replay_x"]) else 1.
            incoming = incoming_weight * torch.einsum("nop,no->p", selection["jac_new"],
                new_baseline.double() - target.double()) / (4 * len(target))
            selected = stable_mask(incoming.square() / selection["h"], cap)
            branch_args = (*args[:4], target, *args[5:])
            branch_objective, _ = prepare_objective(*branch_args)
            accepted, diagnostics = reduced_solve(theta, branch_objective, cfg, selected, callback)
            dense_fallbacks=0
            if policy=="Dense":
                full=accepted
                applied_alpha=alpha
                while True:
                    candidate=theta+applied_alpha*(full-theta)
                    value,_=branch_objective(candidate)
                    if math.isfinite(float(value)) and float(value)<=diagnostics["initial_objective"]:
                        accepted=candidate.detach()
                        break
                    dense_fallbacks+=1
                    applied_alpha=applied_alpha/2 if dense_fallbacks<24 else 0.
            if (not torch.isfinite(accepted).all() or diagnostics.get("solver_failed")
                    or diagnostics["objective_decrease"] is None
                    or not math.isfinite(diagnostics["objective_decrease"])
                    or diagnostics["objective_decrease"] < 0):
                raise ValueError("invalid complete fit during conditional variance audit")
            motions.append((accepted - theta).double())
            with torch.no_grad():
                new_predictions.append(capacitymodel.flat_prediction(model, layout, accepted, data["new_x"]))
                if old_baseline is not None:
                    old_predictions.append(capacitymodel.flat_prediction(model, layout, accepted, data["replay_x"]))
                if development_baseline is not None:
                    development_predictions.append(capacitymodel.flat_prediction(model, layout, accepted, development_x))
            fits.append(dict(selected_indices=selected.tolist(),
                objective_decrease=diagnostics["objective_decrease"],
                projected_gradient_inf_norm=diagnostics["gradient_inf_norm"],
                solver_reason=diagnostics["solver_reason"],
                accepted_steps=diagnostics["accepted_steps"],dense_fallbacks=dense_fallbacks))
        synchronize(theta.device)
        fit_seconds = time.perf_counter() - fit_started
        actual = _motion_summary(torch.stack(motions), selection["jac_new"], selection["jac_replay"])
        direct_new = _prediction_summary(new_predictions, new_baseline)
        direct_old = _prediction_summary(old_predictions, old_baseline) if old_predictions else None
        direct_variance = (direct_new["variance"] if direct_old is None else
                           .5 * (direct_new["variance"] + direct_old["variance"]))
        direct_mean = (direct_new["mean_motion"] if direct_old is None else
                      .5 * (direct_new["mean_motion"] + direct_old["mean_motion"]))
        cheap_variance = cheap["variances"][0]*alpha**2
        ratio = actual["variance"] / cheap_variance if cheap_variance > 0 else None
        result = dict(audit_schema_version=AUDIT_SCHEMA_VERSION, audit_version=AUDIT_VERSION, policy=policy,
            condition=condition, n=snapshot.get("n"), step=snapshot.get("step"),
            forecast_backend=snapshot.get("forecast_backend","diagonal"),
            device=str(theta.device), dtype=str(theta.dtype), parameter_dimension=len(theta),
            status="underprediction" if actual["variance"] > safety * cheap_variance else "finite",
            selected_cap=cap, draws=draws, forecast_draws=forecast_draws,
            selection_draws=selection_draws, safety=safety, ceiling=ceiling, seeds=seeds,
            units="sum54_outputs_mean_grids_Fisher_V_not_KL", conditioning="saved_inputs_and_history",
            cheap_variance=cheap_variance, actual_variance=actual["variance"],
            direct_predictive_variance=direct_variance, ratio=ratio,
            cheap_mean_motion=cheap["mean_motion"][0]*alpha**2, actual_mean_motion=actual["mean_motion"],
            direct_predictive_mean_motion=direct_mean,
            fixed_variance=cheap["fixed_variance"][0], actual=actual,
            direct_incoming=direct_new, direct_replay=direct_old,
            development_panel=(_prediction_summary(development_predictions, development_baseline)
                               if development_predictions else None),
            correlated_small_mask=correlated, fits=fits, objective_metadata=objective_metadata,
            selection=dict(caps=selection["caps"], variances=selection["variances"],
                           numerical_floor=selection["numerical_floor"], floor_count=selection["floor_count"]),
            forecast_seconds=forecast_seconds, fit_seconds=fit_seconds,
            seconds=time.perf_counter() - started)
    callback()
    result = _json_safe(result)
    json.dumps(result, allow_nan=False)
    return result
