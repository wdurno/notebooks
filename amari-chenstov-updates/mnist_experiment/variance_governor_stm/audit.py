"""Independent complete-fit audits, conditioned on saved inputs and history."""

import time

import torch

from mnist_experiment.fisher_memory_stm_capacity import model as capacity_model
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_grid_registration.runner import settings as fit_settings
from mnist_experiment.fisher_memory_regression.config import Recipe
from mnist_experiment.fisher_memory_regression.runtime import synchronize
from mnist_experiment.variance_governor.audit import _motion_summary, _prediction_summary
from .learner import prepare_objective, reduced_solve
from .numerics import forecast_exact as forecast
from .config import component_seed


def run_snapshot(snapshot,cfg,*,c_s,k,draws=16,forecast_draws=128,check=lambda:None):
    started=time.perf_counter()
    theta=snapshot["theta"].to(cfg.device).clone()
    data={name:snapshot[name].to(theta) for name in
          ("new_x","new_y","replay_x","replay_y","ages")}
    settings=fit_settings(cfg,Recipe.from_mapping(snapshot["recipe"]))
    with capacity_model.use_chart("head_r1"),bindings():
        model,layout=capacity_model.build_model(0,device=theta.device,dtype=theta.dtype)
        layout.assert_metadata(snapshot["layout"])
        ltm,stm=(v.to(theta.device) for v in capacity_model.memory_indices(layout))
        k=min(k,len(stm))
        args=(model,layout,theta,data["new_x"],data["new_y"],data["replay_x"],
            data["replay_y"],data["ages"],snapshot["fisher"],snapshot["anchor"],
            "fd_replay_ewc",settings,snapshot["seed"],check)
        objective,metadata=prepare_objective(*args,c_s=c_s)
        measured=forecast(model,layout,theta,data["new_x"],data["new_y"],data["replay_x"],
            snapshot["fisher"],settings,objective,c_s,component_seed(snapshot["seed"],"audit_forecast"),
            draws=forecast_draws,caps=(k,),check=check,keep_responses=True)
        index=measured["caps"].index(k)
        basis=measured["basis"]
        with torch.no_grad():
            baseline=capacity_model.flat_prediction(model,layout,theta,data["new_x"])
            replay_base=capacity_model.flat_prediction(model,layout,theta,data["replay_x"]) if len(data["replay_x"]) else None
            dx=snapshot.get("development_x")
            dx=dx.to(theta) if dx is not None else None
            dev_base=capacity_model.flat_prediction(model,layout,theta,dx) if dx is not None else None
        rng=torch.Generator(device="cpu").manual_seed(component_seed(snapshot["seed"],"audit_complete_fits"))
        motions,new_predictions,old_predictions,dev_predictions,records=[],[],[],[],[]
        for _ in range(draws):
            check()
            target=(baseline.double()+2*torch.randn(baseline.shape,generator=rng,dtype=torch.float64).to(theta.device)).to(theta)
            branch=(*args[:4],target,*args[5:])
            branch_objective,_=prepare_objective(*branch,c_s=c_s)
            accepted,diagnostics=reduced_solve(theta,branch_objective,settings,ltm,stm,basis,k,check)
            if diagnostics["solver_failed"]:
                raise ValueError("complete-fit audit encountered an invalid solver result")
            motions.append((accepted-theta).double())
            with torch.no_grad():
                new_predictions.append(capacity_model.flat_prediction(model,layout,accepted,data["new_x"]))
                if replay_base is not None:
                    old_predictions.append(capacity_model.flat_prediction(model,layout,accepted,data["replay_x"]))
                if dx is not None:
                    dev_predictions.append(capacity_model.flat_prediction(model,layout,accepted,dx))
            records.append(dict(objective_decrease=diagnostics["objective_decrease"],
                projected_gradient=diagnostics["gradient_inf_norm"],solver_reason=diagnostics["solver_reason"],
                ltm_motion=float((accepted[ltm]-theta[ltm]).double().norm()),
                stm_motion=float((accepted[stm]-theta[stm]).double().norm())))
        actual=_motion_summary(torch.stack(motions),measured["jac_new"],measured["jac_replay"])
        new=_prediction_summary(new_predictions,baseline)
        old=_prediction_summary(old_predictions,replay_base) if old_predictions else None
        direct=new["variance"] if old is None else .5*(new["variance"]+old["variance"])
        cheap=measured["variances"][index]
        if cheap<=0:
            raise ValueError("audit has no positive joint forecast variance")
        mean_gap=torch.stack(motions).mean(0)-measured["responses"][index].mean(0)
        synchronize(theta.device)
        return dict(n=snapshot["n"],c_s=c_s,k=k,draws=draws,forecast_draws=forecast_draws,
            forecast_variance=cheap,actual_variance=actual["variance"],
            direct_predictive_variance=direct,variance_ratio=actual["variance"]/cheap,
            actual=actual,mean_response_vector_gap_norm=float(mean_gap.norm()),
            development_panel=_prediction_summary(dev_predictions,dev_base) if dev_predictions else None,
            fits=records,fd_active=metadata["fd_active"],seconds=time.perf_counter()-started,
            qualification="Conditional model-target variance; true tracking bias is unidentified.")
