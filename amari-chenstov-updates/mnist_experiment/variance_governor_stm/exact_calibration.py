"""Regenerate exact variance calibration at saved, unchanged parent states."""

import time

from mnist_experiment.fisher_memory_stm_capacity import model
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_grid_registration.runner import settings as fit_settings
from mnist_experiment.fisher_memory_regression.config import Recipe
from .config import component_seed
from .learner import prepare_objective
from .numerics import forecast_exact


def measure_snapshots(state,cfg,c_s,check=lambda:None):
    rows=[]
    started=time.perf_counter()
    with model.use_chart("head_r1"),bindings():
        network,layout=model.build_model(0,device=cfg.device)
        for snapshot in state["snapshots"]:
            check()
            data={k:snapshot[k].to(cfg.device) for k in
                  ("theta","new_x","new_y","replay_x","replay_y","ages")}
            theta=data["theta"]
            settings=fit_settings(cfg,Recipe.from_mapping(snapshot["recipe"]))
            objective,_=prepare_objective(network,layout,theta,data["new_x"],data["new_y"],
                data["replay_x"],data["replay_y"],data["ages"],snapshot["fisher"],snapshot["anchor"],
                "fd_replay_ewc",settings,snapshot["seed"],check,c_s=c_s)
            measured=forecast_exact(network,layout,theta,data["new_x"],data["new_y"],data["replay_x"],
                snapshot["fisher"],settings,objective,c_s,component_seed(snapshot["seed"],"governor_draws"),
                check=check)
            rows.append(dict(n=snapshot["n"],new_count=len(data["new_x"]),
                governor_caps=measured["caps"],governor_cap_variances=measured["variances"],
                governor_all_open_variance=measured["variances"][-1],
                governor_forecast_seconds=measured["forecast_seconds"],covariance_method="exact_gaussian"))
    return dict(fits=rows,seconds=time.perf_counter()-started,
        covariance_method="exact_gaussian",conditioning="saved parent inputs and history",
        qualification="Sparse saved-state strata; missing strata are reported rather than reconstructed.")
