"""Plan 20 Fix 2 policies on the unchanged nonlinear FD/EWC objective."""

import time

from mnist_experiment.fisher_memory_regression.runtime import synchronize
from mnist_experiment.fisher_memory_stm_capacity.model import memory_indices
from mnist_experiment.variance_governor_stm.learner import prepare_objective, reduced_solve

from .numerics import forecast_exact, input_basis, select_relative


def fit(model, layout, theta, new_x, new_y, replay_x, replay_y, ages, fisher,
        anchor, condition, settings, seed, check_stop=None, *, policy="F", c_s=1.,
        ceiling=None, safety=2., inspect=False, draws=32, objective_observer=None,
        rho=None, return_projector=True):
    """Fit in a single chart built from the pre-fit state and current inputs.

    ``inspect`` and ``draws`` are retained for Fix 1 call compatibility; no
    policy runs diagnostic MC. ``ceiling`` must be None: Relative G controls
    an increment over the frozen forecast, with a common guard canceled.
    A partial projector is detached float64 on CPU; pop it before serialization.
    """
    started = time.perf_counter()
    check = check_stop or (lambda: None)
    if policy not in ("R", "F", "Frozen", "K8", "Relative G"):
        raise ValueError(f"unknown Fix 2 policy: {policy!r}")
    if ceiling is not None:
        raise ValueError("Fix 2 policies do not accept an absolute variance ceiling")
    ltm, stm = (v.to(theta.device) for v in memory_indices(layout))
    n_stm = len(stm)
    measurement, selection = None, None
    select_start = time.perf_counter()
    if policy == "Relative G":
        measurement = forecast_exact(model, layout, theta, new_x, replay_x, fisher,
                                     settings, c_s, check=check)
        selection = select_relative(measurement["caps"], measurement["variances"], rho, safety)
        k = selection["dimension"]
    elif policy == "K8":
        measurement = input_basis(model, layout, theta, new_x, check=check)
        k = min(8, n_stm)
    else:
        k = 0 if policy == "Frozen" else n_stm
    selection_seconds = time.perf_counter() - select_start if measurement is not None else 0.
    basis = measurement["basis"] if measurement is not None else theta.new_empty((n_stm, 0))

    objective, metadata = prepare_objective(model, layout, theta, new_x, new_y,
        replay_x, replay_y, ages, fisher, anchor, condition, settings, seed, check, c_s=c_s)
    optimize_start = time.perf_counter()
    accepted, diagnostics = reduced_solve(theta, objective, settings, ltm, stm, basis, k, check)
    synchronize(theta.device)
    optimize_seconds = time.perf_counter() - optimize_start

    diagnostic_start = time.perf_counter()
    delta_stm = (accepted[stm] - theta[stm]).double()
    factor_a, factor_b = theta[stm].detach().double().tensor_split(2)
    delta_a, delta_b = delta_stm.tensor_split(2)
    basis_seconds = 0.
    tie_at_cutoff = False
    if measurement is not None:
        eigenvalues, health = measurement["eigenvalues"], measurement["spectral_health"]
        tie_at_cutoff = 0 < k < n_stm and float(eigenvalues[k-1] - eigenvalues[k]) <= health["tie_tolerance"]
        basis_seconds = measurement["basis_seconds"]
    diagnostics.update(metadata)
    diagnostics.update(policy=policy, condition=condition, seed=seed,
        total_closure_calls=diagnostics["closure_calls"],
        new_presentations=diagnostics["objective_evaluations"]*len(new_y),
        replay_presentations=diagnostics["objective_evaluations"]*len(replay_y),
        fd_branch_presentations=diagnostics["objective_evaluations"]*2*settings.num_probes*len(replay_y)
            if metadata["fd_active"] else 0,
        governor_selected=len(ltm)+k, governor_ltm_selected=len(ltm), governor_stm_selected=k,
        governor_infeasible=False, governor_ceiling=None, governor_safety=1., governor_mask_age=0,
        governor_tie_at_cutoff=tie_at_cutoff, governor_nonpositive_spread=None,
        governor_ltm_motion=float((accepted[ltm]-theta[ltm]).double().norm()),
        governor_stm_motion=float(delta_stm.norm()),
        governor_factor_a_norm=float(factor_a.norm()), governor_factor_b_norm=float(factor_b.norm()),
        governor_factor_a_motion=float(delta_a.norm()), governor_factor_b_motion=float(delta_b.norm()),
        governor_optimize_seconds=optimize_seconds, governor_selection_seconds=selection_seconds,
        # Forecast time includes the shared basis work; do not add the two.
        governor_forecast_seconds=selection_seconds if selection is not None else 0.,
        governor_basis_seconds=basis_seconds)
    if selection is not None:
        variances, caps = measurement["variances"], measurement["caps"]
        diagnostics.update(governor_rho=float(rho), governor_ceiling=selection["ceiling"],
            governor_variance=variances[selection["index"]], governor_frozen_variance=variances[0],
            governor_all_open_variance=variances[-1], governor_spread=selection["spread"],
            governor_nonpositive_spread=selection["nonpositive_spread"],
            governor_cap_variances=variances, governor_caps=caps,
            governor_variance_boundary_tie_count=selection["boundary_tie_count"],
            governor_variance_roundoff_tolerance=selection["roundoff_tolerance"],
            governor_strict_stm_selected=selection["strict_dimension"],
            governor_negative_variances_clipped=selection["negative_variances_clipped"],
            governor_solve_residual=max(measurement["solve_residuals"]),
            governor_covariance_method=measurement["covariance_method"],
            governor_noise_basis_rows=measurement["noise_basis_rows"])
    if return_projector and 0 < k < n_stm:
        selected = basis[:, :k]
        diagnostics["_stm_projector"] = (selected @ selected.mT).detach().cpu()
    diagnostics["governor_diagnostic_seconds"] = time.perf_counter() - diagnostic_start
    diagnostics["elapsed_seconds"] = time.perf_counter() - started
    if objective_observer:
        objective_observer(accepted.detach().clone(), objective, metadata, diagnostics)
    return accepted.detach(), diagnostics
