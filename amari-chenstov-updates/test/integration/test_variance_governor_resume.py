"""Explicitly requested tiny Plan 20 interruption/resumption validation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("stop", ["pretrain", "mid_solve", "accepted", "eviction"])
def test_smoke_interrupt_then_resume_matches_parent_path(tmp_path, stop):
    root=tmp_path/"recovered"
    reference=tmp_path/"reference"
    def command(path,*extra):
        return [sys.executable,"-m","mnist_experiment.variance_governor.run",
            "--smoke","--device","cpu","--replicas","1","--stage","pilot","--skip-audit",
            "--root",str(path),"--notebook",str(path/"results.ipynb"),*extra]
    interrupted=subprocess.run(command(root,"--smoke-stop-at",stop),capture_output=True,text=True)
    assert interrupted.returncode==2, interrupted.stdout+interrupted.stderr
    finished=subprocess.run(command(root,"--resume","--clear-stop"),capture_output=True,text=True)
    assert finished.returncode==0,finished.stdout+finished.stderr
    baseline=subprocess.run(command(reference),capture_output=True,text=True)
    assert baseline.returncode==0,baseline.stdout+baseline.stderr
    def rows(path):
        result={}
        for candidate in (path/"units").glob("*/summary.json"):
            summary=json.loads(candidate.read_text())
            metrics=json.loads((candidate.parent/"metrics.json").read_text())
            result[summary["method"]]=[{k:r[k] for k in
                ("n","observations","novel_mse","base_mse","novel_accuracy1","base_accuracy1")}
                for r in metrics]
        return result
    assert rows(root)==rows(reference)
