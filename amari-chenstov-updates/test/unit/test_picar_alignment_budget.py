import inspect
import json
from types import SimpleNamespace

import pytest

from numerical_experiment import picar_alignment_budget as budget30
from numerical_experiment import picar_alignment_budget33 as budget33
from numerical_experiment.picar_alignment_coverage import campaign, config


@pytest.fixture(params=(budget30, budget33))
def budget(request):
    return request.param


def run(charged, learning=False):
    identity = {"protocol": {"max_hours": MAX_HOURS}}
    row = {"stage": "collection", "status": "running", "charged_seconds": charged, "max_hours": MAX_HOURS}

    def elapsed():
        return charged

    if elapsed() >= 17.25*3600:
        raise TimeoutError("closing")
    if not learning and elapsed() >= 13.75*3600:
        raise TimeoutError("preparation")
    return identity, row


def test_only_operational_guards_and_display_change(budget):
    module = SimpleNamespace(run=run, MAX_HOURS=18.)
    updated, source = budget.build_runner(module)
    identity, row = updated(20*3600)
    assert identity["protocol"]["max_hours"] == 18. and row["max_hours"] == budget.MAX_HOURS
    with pytest.raises(TimeoutError, match="preparation"):
        updated(budget.PREPARATION_HOURS*3600)
    updated((budget.CLOSING_HOURS-1)*3600, learning=True)
    with pytest.raises(TimeoutError, match="closing"):
        updated(budget.CLOSING_HOURS*3600, learning=True)
    assert module.MAX_HOURS == 18. and module.run is run
    assert str(budget.CLOSING_HOURS) in source and str(budget.PREPARATION_HOURS) in source


def test_actual_frozen_campaign_is_recognized_and_structural_drift_rejected(budget):
    original = inspect.getsource(campaign.run)
    patched = budget.runner_source(original)
    assert "'max_hours': MAX_HOURS" in patched  # Frozen resolved identity stays at18.
    assert f"'max_hours': {budget.MAX_HOURS}" in patched
    assert config.MAX_HOURS == campaign.MAX_HOURS == 18.
    with pytest.raises(ValueError, match="structure changed"):
        budget.runner_source(original.replace("17.25*3600", "17.0*3600"))


def prepare(root, **changes):
    (root/"orchestration").mkdir()
    value = {"version": campaign.VERSION,
        "sources": {"numerical_experiment/picar_alignment_coverage/campaign.py": "frozen"},
        "protocol": {"max_hours": 18., "usable": 4112, "training_minimum": 3228,
            "hidden_size": 128, "ewc_rank": 64, "online_intervals": 1024,
            "streams": 1, "scales": [1, 2, 4], "context_length": 4}}
    (root/"orchestration/config.json").write_text(json.dumps(value))
    (root/"progress.json").write_text(json.dumps({"status": "running", "charged_seconds": 10.36*3600,
        "support_seconds": 1255., **changes}))
    return value


def test_resume_records_producer_preserves_identity_and_keeps_support_cumulative(tmp_path, monkeypatch, budget):
    value = prepare(tmp_path)
    monkeypatch.setattr(config, "fingerprints", lambda: value["sources"])
    before = (tmp_path/"orchestration/config.json").read_bytes()
    seen = []
    monkeypatch.setattr(budget, "build_runner", lambda c: (lambda *a, **k: seen.append((a, k)) or {}, "pass\n"))
    budget.resume(tmp_path, offline=True)
    assert seen[0][0] == (tmp_path,) and seen[0][1]["resume"] and seen[0][1]["offline"]
    assert 1255. <= seen[0][1]["support_seconds"] < 1257.
    assert (tmp_path/"orchestration/config.json").read_bytes() == before
    version = "v1" if budget is budget30 else "v2"
    note = json.loads((tmp_path/f"reporting/budget-extension-{version}/protocol.json").read_text())
    assert note["absolute_ceiling_hours"] == budget.MAX_HOURS and note["performance_repair"] == "deferred"
    assert note["preparation_hard_stop_hours"] + note["protected_online_hours"] == note["scientific_hard_stop_hours"]
    assert note["scientific_hard_stop_hours"] + note["closeout_reserve_hours"] == note["absolute_ceiling_hours"]
    (tmp_path/"STOP").write_text("pause")
    with pytest.raises(ValueError, match="clear-stop"):
        budget.resume(tmp_path)
    budget.resume(tmp_path, clear_stop=True)
    assert not (tmp_path/"STOP").exists() and len(seen) == 2


@pytest.mark.parametrize("kind", ["source", "scope", "exhausted"])
def test_invalid_identity_or_exhausted_budget_never_starts_work(tmp_path, monkeypatch, kind, budget):
    value = prepare(tmp_path, **({"charged_seconds": budget.CLOSING_HOURS*3600} if kind == "exhausted" else {}))
    monkeypatch.setattr(config, "fingerprints", lambda: {} if kind == "source" else value["sources"])
    monkeypatch.setattr(budget, "build_runner", lambda c: pytest.fail("must not start"))
    if kind == "scope":
        value["protocol"]["streams"] = 2
        (tmp_path/"orchestration/config.json").write_text(json.dumps(value))
    with pytest.raises(ValueError):
        budget.resume(tmp_path)
    assert not (tmp_path/"reporting").exists()


def test_completed_readback_never_publishes_or_restarts(tmp_path, budget):
    (tmp_path/"orchestration").mkdir()
    (tmp_path/"orchestration/COMPLETED").touch()
    (tmp_path/"orchestration/summary.json").write_text('{"status":"completed"}')
    assert budget.resume(tmp_path) == {"status": "completed"}
    assert not (tmp_path/"reporting").exists()


def test_budget33_preserves_the_recorded_budget30_producer_and_protocol(tmp_path, monkeypatch):
    value = prepare(tmp_path, charged_seconds=25.75*3600)
    monkeypatch.setattr(config, "fingerprints", lambda: value["sources"])
    for module in (budget30, budget33):
        monkeypatch.setattr(module, "build_runner", lambda c: (lambda *a, **k: {}, "pass\n"))
    budget30.resume(tmp_path)
    original = {p.name: p.read_bytes() for p in (tmp_path/"reporting/budget-extension-v1").iterdir()}
    budget33.resume(tmp_path)
    assert original == {p.name: p.read_bytes() for p in (tmp_path/"reporting/budget-extension-v1").iterdir()}
    note = json.loads((tmp_path/"reporting/budget-extension-v2/protocol.json").read_text())
    assert note["supersedes"] == budget30.VERSION and note["previous_ceiling_hours"] == 30.
    assert note["absolute_ceiling_hours"] == 33.
