import json

import pytest

from numerical_experiment import picar_timely_final_case as finish
from numerical_experiment.picar_timely_coaching import campaign


def prepare(root):
    (root / "orchestration").mkdir()
    (root / "orchestration/config.json").write_text(json.dumps({"version": finish.VERSION, "sources": {},
        "protocol": {"max_hours": 8., "conditions": ["G"], "total": 1024, "learning_hours": 4.75}}))
    (root / "progress.json").write_text(json.dumps({"status": "budget_paused", "stage": "trajectory 1",
        "charged_seconds": 7.76 * 3600, "completed_units": 14, "planned_units": 16,
        "active_progress": {"n": 1032, "stage": "evaluate", "evaluation_preview": [
            {"n": 1024, "environment": "initial_A", "episodes": 8},
            {"n": 1024, "environment": "moderate_A", "episodes": 7}]}}))


def test_last_case_reuses_original_identity_and_preserves_old_protocol(tmp_path, monkeypatch):
    prepare(tmp_path)
    old_protocol = tmp_path / "reporting/closing_reserve/protocol.json"
    old_protocol.parent.mkdir(parents=True)
    old_protocol.write_text("original protocol")
    config = (tmp_path / "orchestration/config.json").read_bytes()
    monkeypatch.setattr(campaign, "read_completed", lambda root: None)
    monkeypatch.setattr(finish, "fingerprints", lambda: {})
    seen = []
    monkeypatch.setattr(campaign, "run", lambda root, **kwargs: seen.append((campaign.CLOSEOUT_HOURS, kwargs)) or {})
    before = campaign.CLOSEOUT_HOURS
    finish.finish(tmp_path, offline=True, support_seconds=2000.)
    assert seen[0][0] == finish.RESERVE_HOURS
    assert seen[0][1]["max_hours"] == 8. and seen[0][1]["resume"] is True
    assert seen[0][1]["support_seconds"] >= 2000.
    assert campaign.CLOSEOUT_HOURS == before
    assert (tmp_path / "orchestration/config.json").read_bytes() == config
    assert old_protocol.read_text() == "original protocol"
    path = tmp_path / "progress.json"
    value = json.loads(path.read_text())
    value.update(status="running", stage="loading pinned frozen Qwen", active_progress={})
    path.write_text(json.dumps(value))
    finish.finish(tmp_path)
    assert len(seen) == 2


@pytest.mark.parametrize("failure", ["extra_learning", "wrong_case_count", "ceiling", "source", "pause"])
def test_rejects_expanded_scope_changed_sources_and_unapproved_pause(tmp_path, monkeypatch, failure):
    prepare(tmp_path)
    monkeypatch.setattr(campaign, "read_completed", lambda root: None)
    monkeypatch.setattr(finish, "fingerprints", lambda: {"changed": "hash"} if failure == "source" else {})
    monkeypatch.setattr(campaign, "run", lambda *a, **k: pytest.fail("must not resume"))
    path = tmp_path / "progress.json"
    value = json.loads(path.read_text())
    if failure == "extra_learning":
        value["active_progress"].update(n=900, stage="fit")
    elif failure == "wrong_case_count":
        value["active_progress"]["evaluation_preview"][-1]["episodes"] = 6
    elif failure == "ceiling":
        value["charged_seconds"] = finish.HARD_STOP_HOURS * 3600
    elif failure == "pause":
        (tmp_path / "STOP").write_text("user pause")
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        finish.finish(tmp_path)
    assert not (tmp_path / "reporting").exists()


def test_completed_readback_never_loads_or_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "read_completed", lambda root: {"completed": True})
    monkeypatch.setattr(campaign, "run", lambda *a, **k: pytest.fail("already complete"))
    assert finish.finish(tmp_path) == {"completed": True}
    assert list(tmp_path.iterdir()) == []
