import json

import pytest

from numerical_experiment import picar_timely_finish as finish
from numerical_experiment.picar_timely_coaching import campaign


def prepare(root, **progress):
    (root / "orchestration").mkdir()
    (root / "orchestration/config.json").write_text(json.dumps({"version": finish.VERSION, "sources": {},
        "protocol": {"max_hours": 8., "conditions": ["G"], "total": 1024, "learning_hours": 4.75}}))
    (root / "progress.json").write_text(json.dumps({"status": "budget_paused", "stage": "trajectory 1",
        "planned_units": 16, "completed_units": 14, "charged_seconds": 7.51 * 3600, **progress}))


def test_only_stop_guard_changes_and_original_run_identity_is_preserved(tmp_path, monkeypatch):
    prepare(tmp_path)
    monkeypatch.setattr(campaign, "read_completed", lambda root: None)
    monkeypatch.setattr(finish, "fingerprints", lambda: {})
    before = (tmp_path / "orchestration/config.json").read_bytes()
    seen = []

    def run(root, **kwargs):
        seen.append((root, kwargs, campaign.CLOSEOUT_HOURS))
        return {"same_science": True}

    monkeypatch.setattr(campaign, "run", run)
    old = campaign.CLOSEOUT_HOURS
    assert finish.finish(tmp_path, offline=True) == {"same_science": True}
    assert seen[0][0] == tmp_path and seen[0][2] == .25
    assert {k: v for k, v in seen[0][1].items() if k != "support_seconds"} == {
        "resume": True, "offline": True, "max_hours": 8.}
    assert seen[0][1]["support_seconds"] >= 0
    assert campaign.CLOSEOUT_HOURS == old and (tmp_path / "orchestration/config.json").read_bytes() == before
    note = json.loads((tmp_path / "reporting/closing_reserve/protocol.json").read_text())
    assert note["absolute_ceiling_hours"] == 8. and note["scientific_hard_stop_hours"] == 7.75


@pytest.mark.parametrize("fields", [{"status": "running"}, {"status": "paused"},
    {"stage": "trajectory 0"}, {"charged_seconds": 7.75 * 3600}])
def test_running_user_paused_wrong_stage_or_exhausted_runs_are_not_resumed(tmp_path, monkeypatch, fields):
    prepare(tmp_path, **fields)
    monkeypatch.setattr(campaign, "read_completed", lambda root: None)
    monkeypatch.setattr(campaign, "run", lambda *a, **k: pytest.fail("must not start work"))
    with pytest.raises(ValueError):
        finish.finish(tmp_path)
    assert not (tmp_path / "reporting").exists()


def test_complete_readback_never_writes_or_restarts(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "read_completed", lambda root: {"completed": True})
    monkeypatch.setattr(campaign, "run", lambda *a, **k: pytest.fail("already complete"))
    assert finish.finish(tmp_path) == {"completed": True}
    assert list(tmp_path.iterdir()) == []


def test_activated_wrapper_resumes_after_reboot_and_requires_explicit_pause_clear(tmp_path, monkeypatch):
    prepare(tmp_path)
    monkeypatch.setattr(campaign, "read_completed", lambda root: None)
    monkeypatch.setattr(finish, "fingerprints", lambda: {})
    seen = []
    monkeypatch.setattr(campaign, "run", lambda *a, **k: seen.append(k) or {})
    finish.finish(tmp_path)
    path = tmp_path / "progress.json"
    value = json.loads(path.read_text())
    value.update(status="running", stage="software")
    path.write_text(json.dumps(value))
    finish.finish(tmp_path)
    assert len(seen) == 2
    value["status"] = "paused"
    path.write_text(json.dumps(value))
    (tmp_path / "STOP").write_text("user pause")
    with pytest.raises(ValueError, match="clear-stop"):
        finish.finish(tmp_path)
    assert (tmp_path / "STOP").exists()
    finish.finish(tmp_path, clear_stop=True)
    assert not (tmp_path / "STOP").exists() and len(seen) == 3


def test_post_borrow_bootstrap_budget_stop_keeps_final_stream_eligible(tmp_path, monkeypatch):
    prepare(tmp_path, stage="loading pinned frozen Qwen", completed_trajectories=1)
    monkeypatch.setattr(campaign, "read_completed", lambda root: None)
    monkeypatch.setattr(finish, "fingerprints", lambda: {})
    monkeypatch.setattr(campaign, "run", lambda *a, **k: {"resumed_same_run": True})
    assert finish.finish(tmp_path) == {"resumed_same_run": True}
