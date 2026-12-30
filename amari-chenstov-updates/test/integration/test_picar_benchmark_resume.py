"""Small actual PyBullet collection, training and interruption comparison."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import torch


def _command(root, *flags):
    return [sys.executable, "-m", "numerical_experiment.picar_benchmark", "smoke",
            "--device", os.environ.get("PLAN24_SMOKE_DEVICE", "cpu"), "--root", str(root), *flags]


def _summaries(root):
    return {p.parent.name: json.loads(p.read_text()) for p in root.glob("units/*/summary.json")}


def test_interrupted_and_uninterrupted_paths_agree(tmp_path):
    pytest.importorskip("pybullet")
    a, b = (tmp_path / name for name in ("continuous", "resumed"))
    with subprocess.Popen(_command(b)) as process:
        deadline = time.monotonic() + 80
        while not (b / "units/teacher-training-0000/COMPLETED").is_file():
            if time.monotonic() > deadline or process.poll() is not None:
                process.kill()
                pytest.fail("Smoke never reached the first sealed demonstration")
            time.sleep(.02)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=50) == 0
    assert json.loads((b / "status.json").read_text())["state"] == "paused"
    sealed_before = (b / "units/teacher-training-0000/COMPLETED").read_bytes()
    subprocess.run(_command(b, "--resume"), check=True, timeout=105)
    subprocess.run(_command(a), check=True, timeout=105)
    assert (b / "units/teacher-training-0000/COMPLETED").read_bytes() == sealed_before
    outcomes = [_summaries(root) for root in (a, b)]
    assert outcomes[0].keys() == outcomes[1].keys()
    for key in outcomes[0]:
        for field in ("episodes", "admission", "training_rows", "best_validation_loss"):
            assert outcomes[0][key].get(field) == outcomes[1][key].get(field)
    states = [torch.load(root / "units/visual-fit/best.pt", weights_only=True) for root in (a, b)]
    assert all(torch.equal(tensor, states[1][key]) for key, tensor in states[0].items())
    for root in (a, b):
        ids = [json.loads(line)["id"] for line in (root / "events.jsonl").read_text().splitlines()]
        assert len(ids) == len(set(ids))
        assert json.loads((root / "status.json").read_text())["state"] == "completed"
