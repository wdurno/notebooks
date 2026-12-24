"""Requested Fix 1 CPU interruptions reproduce the accepted predictive path."""

import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize("stop",["pretrain","mid_solve","accepted","eviction"])
def test_interrupt_then_resume(tmp_path,stop):
    def run(path,*extra):
        return subprocess.run([sys.executable,"-m","mnist_experiment.variance_governor_stm.run",
            "--smoke","--device","cpu","--replicas","1","--stage","pilot",
            "--root",str(path),"--notebook",str(path/"results.ipynb"),*extra],capture_output=True,text=True)
    interrupted=run(tmp_path/"resumed","--smoke-stop-at",stop)
    assert interrupted.returncode==2,interrupted.stdout+interrupted.stderr
    resumed=run(tmp_path/"resumed","--resume","--clear-stop")
    assert resumed.returncode==0,resumed.stdout+resumed.stderr
    reference=run(tmp_path/"reference")
    assert reference.returncode==0,reference.stdout+reference.stderr
    def rows(root):
        path=next((root/"units").glob("*/metrics.json"))
        return [{k:r[k] for k in ("n","observations","novel_mse","base_mse")}
                for r in json.loads(path.read_text())]
    assert rows(tmp_path/"resumed")==rows(tmp_path/"reference")


def test_governed_exact_covariance_arrival_resume_matches_uninterrupted(tmp_path):
    from mnist_experiment.fisher_memory.artifacts import Store
    from mnist_experiment.fisher_memory.control import StopRequested
    from mnist_experiment.fisher_memory_grid_registration.data import MNISTSource
    from mnist_experiment.fisher_memory_regression.runtime import RuntimeBudget,setup_torch
    from mnist_experiment.variance_governor_stm.config import configuration,recipe,DATA
    from mnist_experiment.variance_governor_stm.runner import Runner

    cfg=configuration(smoke=True,device="cpu")
    setup_torch(cfg)
    def execute(root,*,resume=False,stop=None):
        with Store(root,{"purpose":"governed-resume-integration"},resume=resume) as store:
            budget=RuntimeBudget(store,allocation_seconds=36000)
            try:
                runner=Runner(cfg,store,MNISTSource(DATA),budget,policy="G",key="G-test",c_s=1.,
                    ceiling=.0001,safety=1.,draws=8,stop_at=stop)
                return runner.run_policy("development--grid",0,"development",recipe(cfg,"G"))
            finally:
                budget.close()
    with pytest.raises(StopRequested):
        execute(tmp_path/"governed-recovered",stop="accepted")
    recovered=execute(tmp_path/"governed-recovered",resume=True)
    reference=execute(tmp_path/"governed-reference")
    select=lambda r:[{k:m[k] for k in ("n","observations","novel_mse","base_mse")} for m in r["metrics"]]
    assert select(recovered)==select(reference)
    assert [f["governor_cap_variances"] for f in recovered["fits"]]==[
        f["governor_cap_variances"] for f in reference["fits"]]
