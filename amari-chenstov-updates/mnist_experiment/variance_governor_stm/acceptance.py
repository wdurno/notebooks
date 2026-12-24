"""Saved-state parent/all-open acceptance, without updating training artifacts."""

import argparse
import json
from pathlib import Path
import time

import torch

from mnist_experiment.fisher_memory_stm_capacity import model as capacity_model
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_grid_registration.learner import fit_step as parent_fit
from mnist_experiment.fisher_memory_grid_registration.runner import settings as fit_settings
from mnist_experiment.fisher_memory_regression.config import Recipe
from mnist_experiment.fisher_memory_regression.runtime import setup_torch,read_json
from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint
from .config import configuration
from .learner import fit
from .runtime import charge,atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    started=time.perf_counter()
    cfg=configuration(smoke=True,device=args.device)
    setup_torch(cfg)
    unit=next(path.parent.name for path in (args.source/"units").glob("*/summary.json")
              if read_json(path)["recipe"]["method"]=="fd_replay_ewc"
              and read_json(path)["partition"]=="development"
              and path.parent.name.startswith("F-cs1--"))
    state=load_checkpoint(args.source,unit)
    snapshot=state["snapshots"][-1]
    theta=snapshot["theta"].to(args.device)
    tensors={k:snapshot[k].to(theta) for k in ("new_x","new_y","replay_x","replay_y","ages")}
    settings=fit_settings(cfg,Recipe.from_mapping(snapshot["recipe"]))
    with capacity_model.use_chart("head_r1"),bindings():
        model,layout=capacity_model.build_model(0,device=args.device,dtype=theta.dtype)
        call=(model,layout,theta,tensors["new_x"],tensors["new_y"],tensors["replay_x"],
            tensors["replay_y"],tensors["ages"],snapshot["fisher"],snapshot["anchor"],
            "fd_replay_ewc",settings,snapshot["seed"])
        parent,pd=parent_fit(*call)
        incumbent,fd=fit(*call,policy="F",c_s=1.,inspect=True,draws=8)
        governed,gd=fit(*call,policy="G",c_s=1.,ceiling=1e100,draws=8)
        torch.testing.assert_close(parent,incumbent,rtol=0,atol=0)
        torch.testing.assert_close(parent,governed,rtol=0,atol=0)
        assert pd["final_objective"]==fd["final_objective"]==gd["final_objective"]
        assert gd["governor_stm_selected"]==108
    seconds=time.perf_counter()-started
    result=dict(status="passed",device=args.device,seconds=seconds,
        exact_incumbent_parent_parity=True,exact_all_open_parent_parity=True,
        objective=pd["final_objective"],forecast_seconds=gd["governor_forecast_seconds"])
    atomic_json(args.output,result)
    charge(seconds,"Saved-state CUDA parent and all-open parity acceptance")
    print(json.dumps(result))


if __name__=="__main__":
    main()
