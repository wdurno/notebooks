"""True coordinate-restricted fits of the unchanged grid objective."""

import math
import time

import torch

from mnist_experiment.fisher_memory.learner import _bounded_solve
from mnist_experiment.fisher_memory_grid_registration.learner import prepare_objective
from mnist_experiment.fisher_memory_stm_capacity.model import memory_indices
from mnist_experiment.fisher_memory_regression.runtime import synchronize
from .config import CAPS, component_seed
from .numerics import forecast, choose_cap


def reduced_solve(start, objective, cfg, indices, check_stop=None):
    indices = torch.as_tensor(indices, device=start.device, dtype=torch.long)
    if len(indices) != len(indices.unique()) or (len(indices) and
            (int(indices.min()) < 0 or int(indices.max()) >= len(start))):
        raise ValueError("invalid reduced coordinate indices")
    if len(indices) == len(start):
        return _bounded_solve(start, objective, cfg, check_stop)
    if not len(indices):
        parameter = start.detach().clone().requires_grad_()
        value, parts = objective(parameter)
        gradient, = torch.autograd.grad(value, parameter)
        scalar = float(value.detach())
        return start.detach().clone(), dict(solver=cfg.solver, solver_reason="empty_mask",
            closure_calls=1, objective_evaluations=1, iterations=0, accepted_steps=0,
            initial_objective=scalar, final_objective=scalar, objective_decrease=0.,
            gradient_inf_norm=0., full_gradient_inf_norm=float(gradient.abs().max()),
            converged=True, evaluation_limit_reached=False, parameter_change_norm=0.,
            rejected_objective_increase=0., objective_roundoff_tolerance=0., solver_failed=False,
            solver_seconds=0., **{f"final_{k}":float(v.detach()) for k,v in parts.items()})
    fixed = start.detach().clone()
    def reduced(z):
        return objective(fixed.index_copy(0, indices, z))
    accepted, diagnostics = _bounded_solve(start[indices], reduced, cfg, check_stop)
    full = fixed.index_copy(0, indices, accepted)
    diagnostics["parameter_change_norm"] = float((full - start).double().norm())
    return full, diagnostics


def fit(model, layout, theta, new_x, new_y, replay_x, replay_y, ages, fisher,
        anchor, condition, settings, seed, check_stop=None, *, policy="B",
        ceiling=None, safety=1., draws=32, inspect_forecast=False,
        objective_observer=None,forecast_backend="diagonal"):
    check = check_stop or (lambda: None)
    started = time.perf_counter()
    objective, metadata = prepare_objective(model, layout, theta, new_x, new_y,
        replay_x, replay_y, ages, fisher, anchor, condition, settings, seed, check)
    treatment = policy in ("C", "D", "Dense")
    measurement = None
    caps = tuple(k for k in CAPS if k <= len(theta))
    if len(theta) not in caps:
        caps = (*caps, len(theta))
    if treatment or inspect_forecast:
        measurement = forecast(model, layout, theta, new_x, new_y, replay_x, replay_y,
            fisher, settings, objective, component_seed(seed, "governor_draws"), caps,
            draws=draws, check=check,backend=forecast_backend)
    indices = torch.arange(len(theta), device=theta.device)
    selected = len(theta)
    index = len(caps) - 1
    alpha = 1.
    if policy in ("C", "D"):
        index = choose_cap(measurement, ceiling, safety)
        selected = measurement["caps"][index]
        indices = measurement["order"][:selected]
    optimization_start = time.perf_counter()
    accepted, diagnostics = reduced_solve(theta, objective, settings, indices, check)
    synchronize(theta.device)
    optimize_seconds = time.perf_counter() - optimization_start
    fallback = 0
    if policy == "Dense":
        diagnostics.update(full_fit_gradient_inf_norm=diagnostics["gradient_inf_norm"],
                           full_fit_converged=diagnostics["converged"],
                           full_fit_solver_reason=diagnostics["solver_reason"])
        variance = measurement["variances"][-1]
        alpha = min(1., math.sqrt(ceiling / (safety * variance))) if variance > 0 else 1.
        full = accepted
        base = diagnostics["initial_objective"]
        while True:
            candidate = theta + alpha * (full - theta)
            value, parts = objective(candidate)
            if math.isfinite(float(value)) and float(value) <= base:
                accepted = candidate.detach()
                diagnostics.update(final_objective=float(value), objective_decrease=base-float(value),
                    **{f"final_{k}":float(v.detach()) for k,v in parts.items()})
                break
            fallback += 1
            alpha = alpha / 2 if fallback < 24 else 0.
        diagnostics["parameter_change_norm"] = float((accepted - theta).double().norm())
        parameter=accepted.detach().clone().requires_grad_()
        value,_=objective(parameter)
        gradient,=torch.autograd.grad(value,parameter)
        diagnostics.update(gradient_inf_norm=float(gradient.abs().max()),
            converged=float(gradient.abs().max())<=settings.tolerance_grad,
            solver_reason="dense_contraction" if alpha<1 else diagnostics["solver_reason"])
    ltm, stm = memory_indices(layout)
    ltm_selected = int(torch.isin(indices.cpu(), ltm).sum())
    diagnostics.update(metadata)
    diagnostics.update(policy=policy, condition=condition, seed=seed,
        elapsed_seconds=time.perf_counter()-started, total_closure_calls=diagnostics["closure_calls"],
        new_presentations=diagnostics["objective_evaluations"]*len(new_y),
        replay_presentations=diagnostics["objective_evaluations"]*len(replay_y),
        fd_branch_presentations=diagnostics["objective_evaluations"]*2*settings.num_probes*len(replay_y)
            if metadata["fd_active"] else 0,
        governor_selected=selected, governor_ltm_selected=ltm_selected,
        governor_stm_selected=selected-ltm_selected, governor_selected_indices=indices.cpu().tolist(),
        governor_ceiling=ceiling, governor_safety=safety, governor_alpha=alpha,
        governor_dense_fallbacks=fallback, governor_optimize_seconds=optimize_seconds,
        governor_forecast_seconds=measurement["forecast_seconds"] if measurement else 0.,
        governor_mask_age=0,governor_backend=forecast_backend)
    if measurement:
        scalar_variance=alpha**2 if policy=="Dense" else 1.
        diagnostics.update(governor_variance=measurement["variances"][index]*scalar_variance,
            governor_fixed_variance=measurement["fixed_variance"][index]*scalar_variance,
            governor_mean_motion=measurement["mean_motion"][index]*scalar_variance,
            governor_all_open_variance=measurement["variances"][-1],
            governor_cap_variances=measurement["variances"],
            governor_floor=measurement["numerical_floor"], governor_floor_count=measurement["floor_count"],
            governor_caps=measurement["caps"], governor_draws=draws)
    if objective_observer is not None:
        objective_observer(accepted.detach().clone(), objective, metadata, diagnostics)
    return accepted.detach(), diagnostics
