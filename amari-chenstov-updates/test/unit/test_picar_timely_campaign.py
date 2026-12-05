import hashlib
from pathlib import Path

import pytest

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_timely_coaching import VERSION
from numerical_experiment.picar_timely_coaching.campaign import read_completed, run


def tree(root):
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def test_completed_readback_is_readonly_without_model_or_sources(tmp_path, monkeypatch):
    config = {"version": VERSION, "protocol": {"max_hours": 8.}, "model_path": "/tmp/fix8-pinned-model"}
    with RunStore(tmp_path / "orchestration", config, checkpoint_policy="journal-v1") as store:
        store.checkpoint({"done": True})
        store.complete({"version": VERSION, "status": "completed"})
    before = tree(tmp_path)
    assert run(tmp_path, resume=True)["status"] == "completed"
    assert before == tree(tmp_path)
    with pytest.raises(ValueError, match="model override"):
        read_completed(tmp_path, model_path=tmp_path / "different")
    with pytest.raises(ValueError, match="ceiling"):
        read_completed(tmp_path, max_hours=7.)
    assert before == tree(tmp_path)


def test_budget_validation_precedes_source_resolution(tmp_path):
    for invalid in (-1., 0., 9., float("inf"), float("nan")):
        with pytest.raises(ValueError, match="eight-hour"):
            run(tmp_path, max_hours=invalid)
    with pytest.raises(ValueError, match="support seconds"):
        run(tmp_path, support_seconds=-1)
    assert not list(tmp_path.iterdir())
