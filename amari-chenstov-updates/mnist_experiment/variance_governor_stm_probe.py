"""Read-only exact-versus-Monte-Carlo conditional variance diagnostic."""

import argparse
import json
from pathlib import Path
import time

import torch

from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint
from mnist_experiment.fisher_memory_stm_capacity import model
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_grid_registration.runner import settings as fit_settings
from mnist_experiment.fisher_memory_regression.config import Recipe
from mnist_experiment.fisher_memory_regression.runtime import setup_torch,read_json,synchronize,file_digest
from mnist_experiment.variance_governor_correlated_probe import _operator
from mnist_experiment.variance_governor_stm.config import ROOT,configuration,component_seed,CAPS
from mnist_experiment.variance_governor_stm.numerics import forecast,joint_responses,metric_values
from mnist_experiment.variance_governor_stm.learner import prepare_objective
from mnist_experiment.variance_governor_stm.runtime import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    started=time.perf_counter()
    cfg=configuration(device="cuda")
    setup_torch(cfg)
    unit=next(p.parent.name for p in (args.root/"units").glob("*/summary.json")
        if read_json(p).get("partition")=="development" and read_json(p).get("replica")==0
        and p.parent.name.startswith("F-cs1--"))
    state=load_checkpoint(args.root,unit)
    snapshots=state["snapshots"]
    chosen=[snapshots[i] for i in sorted(set((0,len(snapshots)//2,len(snapshots)-1)))]
    results=[]
    with model.use_chart("head_r1"),bindings():
        network,layout=model.build_model(0,device="cuda",dtype=torch.float32)
        ltm,stm=(v.to("cuda") for v in model.memory_indices(layout))
        for snapshot in chosen:
            data={k:snapshot[k].to("cuda") for k in ("theta","new_x","new_y","replay_x","replay_y","ages")}
            theta=data["theta"]
            settings=fit_settings(cfg,Recipe.from_mapping(snapshot["recipe"]))
            objective,_=prepare_objective(network,layout,theta,data["new_x"],data["new_y"],
                data["replay_x"],data["replay_y"],data["ages"],snapshot["fisher"],snapshot["anchor"],
                "fd_replay_ewc",settings,snapshot["seed"],c_s=1.)
            measurement=forecast(network,layout,theta,data["new_x"],data["new_y"],data["replay_x"],
                snapshot["fisher"],settings,objective,1.,component_seed(snapshot["seed"],"governor_draws"))
            jn,jr=measurement["jac_new"],measurement["jac_replay"]
            diagonal,factor,dense,_,_= _operator(measurement,snapshot["fisher"],ltm,settings)
            assert dense is None
            weight=.5 if len(jr) else 1.
            rhs=weight*jn.reshape(-1,len(theta))/(2*len(jn))
            synchronize("cuda")
            tick=time.perf_counter()
            exact,residuals=joint_responses(diagonal,factor,ltm,stm,measurement["basis"],rhs,CAPS)
            exact_variances=[float(metric_values(d,jn,jr).sum()) for d in exact]
            synchronize("cuda")
            exact_seconds=time.perf_counter()-tick
            repeat=[]
            rng=torch.Generator(device="cpu").manual_seed(component_seed(snapshot["seed"],"mc_probe_repeats"))
            tick=time.perf_counter()
            for _ in range(10):
                noise=torch.randn((32,len(rhs)),generator=rng,dtype=torch.float64).to("cuda")
                responses,_=joint_responses(diagonal,factor,ltm,stm,measurement["basis"],noise@rhs,[108])
                centered=responses[0]-responses[0].mean(0)
                repeat.append(float(metric_values(centered,jn,jr).sum()/31))
            synchronize("cuda")
            results.append(dict(n=snapshot["n"],incoming=len(jn),caps=list(CAPS),
                exact_variances=exact_variances,mc32_variances=measurement["variances"],
                mc32_repeated_all_open=repeat,mc32_all_open_relative_sd=float(torch.tensor(repeat).std()/exact_variances[-1]),
                full_minus_frozen_relative=(exact_variances[-1]-exact_variances[0])/exact_variances[-1],
                exact_response_seconds=exact_seconds,mc32_full_forecast_seconds=measurement["forecast_seconds"],
                mc32_response_seconds=(time.perf_counter()-tick)/10,max_residual=max(residuals)))
    result=dict(status="completed",seconds=time.perf_counter()-started,source_sha256=file_digest(Path(__file__)),
        source_root=str(args.root),source_unit=unit,results=results,
        qualification="Read-only Gaussian covariance diagnostic; no training or calibration decisions changed.")
    atomic_json(args.output,result)
    print(json.dumps(result))


if __name__=="__main__":
    main()
