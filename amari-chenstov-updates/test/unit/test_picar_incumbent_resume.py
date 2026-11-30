"""Post-run metadata safety: no writes, model loading or source replay on readback."""

import hashlib
import json

import pytest

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_initialization_repair import campaign, sources


def test_reuse_index_is_write_once_and_rejects_changed_identity(tmp_path):
    value = {"root": "source", "units": []}
    campaign.publish_reuse_index(tmp_path, value)
    path = tmp_path / "reused_units.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    campaign.publish_reuse_index(tmp_path, value)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    with pytest.raises(ValueError, match="differs"):
        campaign.publish_reuse_index(tmp_path, {"root": "other", "units": []})
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_completed_resume_is_read_only_and_never_loads_model_or_source(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    config = {"version": campaign.VERSION, "source": str(tmp_path / "source"),
        "rank_source": str(tmp_path / "ranks"), "model_path": None, "prior_attempt": {},
        "reuse_development": {}, "handoff_review": {}, "protocol": {"active_ceiling_hours": 10.}}
    with RunStore(root / "orchestration", config, checkpoint_policy="journal-v1") as store:
        store.checkpoint({"status": "completed"})
        store.complete({"status": "completed", "exports": []})
    (root / "reused_units.json").write_text(json.dumps({"units": []}))
    def snapshot():
        return {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                for p in root.rglob("*") if p.is_file()}
    before = snapshot()
    def forbidden(*args, **kwargs):
        raise AssertionError("completed readback attempted source/model work")
    monkeypatch.setattr(sources, "resolve", forbidden)
    result = campaign.run(root, source=config["source"], rank_source=config["rank_source"], resume=True)
    assert result == {"status": "completed", "exports": []} and snapshot() == before
    with pytest.raises(ValueError, match="source settings"):
        campaign.run(root, source=tmp_path / "changed", rank_source=config["rank_source"], resume=True)
    with pytest.raises(ValueError, match="active ceiling"):
        campaign.run(root, source=config["source"], rank_source=config["rank_source"], resume=True, max_hours=5.)
    assert snapshot() == before
