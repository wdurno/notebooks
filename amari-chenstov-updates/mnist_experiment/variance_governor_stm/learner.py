"""Original nonlinear objective with separate STM ridge and frozen STM chart."""

import math
import time

import torch

from mnist_experiment.fisher_memory.learner import _bounded_solve, _fisher_matrix
from mnist_experiment.fisher_memory_grid_registration.learner import prepare_objective as parent_objective
from mnist_experiment.fisher_memory_stm_capacity.model import memory_indices
from mnist_experiment.fisher_memory_regression.runtime import synchronize
from .config import component_seed
from .numerics import forecast, forecast_exact
from .basis import select_dimension


def prepare_objective(*args, c_s=None, **kwargs):
    objective, metadata = parent_objective(*args, **kwargs)
    model, layout, start = args[:3]
    fisher, settings = args[8], args[11]
    c_s = settings.ridge_ratio if c_s is None else c_s
    if not math.isfinite(c_s) or c_s <= 0:
        raise ValueError("positive STM ridge required")
    metadata = dict(metadata, c_l=settings.ridge_ratio, c_s=c_s)
    if c_s == settings.ridge_ratio:
        return objective, metadata
    ltm, stm = (v.to(start.device) for v in memory_indices(layout))
    s_g = float(_fisher_matrix(fisher, device=start.device).trace() / len(ltm))
    coefficient = (1-settings.pi)/settings.pi * s_g * (c_s-settings.ridge_ratio)/2
    fixed = start[stm].detach().double().clone()
    def split(candidate):
        value, parts = objective(candidate)
        correction = coefficient * (candidate[stm].double() - fixed).square().sum()
        return value + correction, {**parts, "ridge": parts["ridge"] + correction}
    return split, metadata


def reduced_solve(start, objective, settings, ltm, stm, basis, k, check=None):
    ltm, stm = ltm.to(start.device), stm.to(start.device)
    if k == len(stm):
        return _bounded_solve(start, objective, settings, check)
    fixed = start.detach().clone()
    selected = basis[:, :k].to(start)
    def expand(z):
        candidate = fixed.index_copy(0, ltm, fixed[ltm] + z[:len(ltm)])
        return candidate.index_copy(0, stm, fixed[stm] + selected @ z[len(ltm):])
    def reduced(z):
        return objective(expand(z))
    z = start.new_zeros(len(ltm) + k)
    accepted, diagnostics = _bounded_solve(z, reduced, settings, check)
    full = expand(accepted).detach()
    diagnostics["parameter_change_norm"] = float((full - start).double().norm())
    return full, diagnostics


def fit(model, layout, theta, new_x, new_y, replay_x, replay_y, ages, fisher,
        anchor, condition, settings, seed, check_stop=None, *, policy="F", c_s=1.,
        ceiling=None, safety=2., inspect=False, draws=32, objective_observer=None):
    started = time.perf_counter()
    check = check_stop or (lambda: None)
    objective, metadata = prepare_objective(model, layout, theta, new_x, new_y,
        replay_x, replay_y, ages, fisher, anchor, condition, settings, seed,
        check, c_s=c_s)
    ltm, stm = (v.to(theta.device) for v in memory_indices(layout))
    measurement = None
    governed = policy.startswith("G")
    if governed or inspect:
        response_forecast = forecast_exact if governed else forecast
        measurement = response_forecast(model, layout, theta, new_x, new_y, replay_x,
            fisher, settings, objective, c_s, component_seed(seed, "governor_draws"),
            draws=draws, check=check)
    selection = dict(dimension=len(stm), index=-1, feasible=True)
    if governed:
        selection = select_dimension(measurement["caps"], measurement["variances"], ceiling, safety)
    k = selection["dimension"]
    optimize_start = time.perf_counter()
    basis = measurement["basis"] if measurement else None
    accepted, diagnostics = reduced_solve(theta, objective, settings, ltm, stm, basis, k, check)
    synchronize(theta.device)
    diagnostics.update(metadata)
    diagnostics.update(policy=policy, condition=condition, seed=seed,
        elapsed_seconds=time.perf_counter()-started,
        total_closure_calls=diagnostics["closure_calls"],
        new_presentations=diagnostics["objective_evaluations"]*len(new_y),
        replay_presentations=diagnostics["objective_evaluations"]*len(replay_y),
        fd_branch_presentations=diagnostics["objective_evaluations"]*2*settings.num_probes*len(replay_y)
            if metadata["fd_active"] else 0,
        governor_selected=len(ltm)+k, governor_ltm_selected=len(ltm), governor_stm_selected=k,
        governor_infeasible=not selection["feasible"], governor_ceiling=ceiling,
        governor_safety=safety, governor_mask_age=0,
        governor_ltm_motion=float((accepted[ltm]-theta[ltm]).double().norm()),
        governor_stm_motion=float((accepted[stm]-theta[stm]).double().norm()),
        governor_factor_a_norm=float(theta[stm[:len(stm)//2]].double().norm()),
        governor_factor_b_norm=float(theta[stm[len(stm)//2:]].double().norm()),
        governor_optimize_seconds=time.perf_counter()-optimize_start,
        governor_forecast_seconds=measurement["forecast_seconds"] if measurement else 0.,
        governor_basis_seconds=measurement["basis_seconds"] if measurement else 0.)
    if measurement:
        i = selection["index"]
        diagnostics.update(governor_variance=measurement["variances"][i],
            governor_mean_motion=measurement["mean_motion"][i],
            governor_all_open_variance=measurement["variances"][-1],
            governor_cap_variances=measurement["variances"], governor_caps=measurement["caps"],
            governor_solve_residual=max(measurement["solve_residuals"]),
            governor_spectrum=measurement["eigenvalues"].cpu().tolist(),
            governor_spectral_health=measurement["spectral_health"])
    if objective_observer:
        objective_observer(accepted.detach().clone(), objective, metadata, diagnostics)
    return accepted.detach(), diagnostics
