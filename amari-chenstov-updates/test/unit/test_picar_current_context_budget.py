import ast
import inspect
import json
from types import SimpleNamespace

import pytest

from numerical_experiment import picar_current_context_budget as budget
from numerical_experiment.picar_current_context import campaign, config


def run(charged):
    identity = {"protocol": {"max_hours": MAX_HOURS}}
    row = {"stage": "trajectory", "status": "running", "charged_seconds": charged, "max_hours": MAX_HOURS}

    def elapsed():
        return charged

    if elapsed() >= (MAX_HOURS-1)*3600:
        raise TimeoutError("closing")
    result = fresh_budget({}, {}, {}, {}, MAX_HOURS-elapsed()/3600-1.)
    return identity, row, result


def test_only_three_operational_expressions_change_and_original_globals_stay_frozen(monkeypatch):
    received = []
    monkeypatch.setattr(budget, "fresh_budget", lambda *args: received.append(args[-1]) or {})
    module = SimpleNamespace(run=run, MAX_HOURS=24.)
    updated, source = budget.build_runner(module)
    identity, row, _ = updated(25*3600)
    assert identity["protocol"]["max_hours"] == 24.
    assert row["max_hours"] == 30. and received == [4.]
    with pytest.raises(TimeoutError, match="closing"):
        updated(29*3600)
    assert module.MAX_HOURS == 24. and module.run is run
    tree = ast.parse(inspect.getsource(run))
    patched = ast.parse(source)
    # Reversing only the three authorized operational replacements restores the
    # complete original AST, including its scientific identity and function body.
    nodes = list(ast.walk(patched))
    displays = [n for n in nodes if isinstance(n, ast.Dict) and any(
        isinstance(k, ast.Constant) and k.value == "stage" for k in n.keys)]
    display = displays[0]
    index = next(i for i, k in enumerate(display.keys) if k.value == "max_hours")
    display.values[index] = ast.Name(id="MAX_HOURS", ctx=ast.Load())
    guard = next(n for n in nodes if isinstance(n, ast.Compare))
    guard.comparators[0] = ast.parse("(MAX_HOURS-1)*3600", mode="eval").body
    allocation = next(n for n in nodes if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name) and n.func.id == "fresh_budget")
    allocation.args[-1] = ast.parse("MAX_HOURS-elapsed()/3600-1.", mode="eval").body
    assert ast.dump(tree, include_attributes=False) == ast.dump(patched, include_attributes=False)


def test_actual_campaign_recognized_and_structural_drift_rejected():
    source = inspect.getsource(campaign.run)
    result = budget.runner_source(source)
    assert "'max_hours': MAX_HOURS" in result
    assert "'max_hours': 30.0" in result
    assert campaign.MAX_HOURS == config.MAX_HOURS == 24.
    for old, new in (("(MAX_HOURS-1)*3600", "(MAX_HOURS-2)*3600"),
                     ("MAX_HOURS-elapsed()/3600-1.", "MAX_HOURS-elapsed()/3600-2.")):
        with pytest.raises(ValueError, match="structure changed|allocation-clock"):
            budget.runner_source(source.replace(old, new))


def test_two_complete_paired_seeds_required_without_relaxing_cost_guard():
    result = {"active_seconds": 3600.}
    baseline = {"active_seconds": 300.}
    selected = budget.fresh_budget(result, result, result, baseline, 8.)
    assert selected["assessment_replicas"] == selected["required_assessment_replicas"] == 2
    assert selected["paired_seed_forecast_hours"] == pytest.approx((3+300/3600+.1)*1.15)
    with pytest.raises(TimeoutError, match="two required"):
        budget.fresh_budget(result, result, result, baseline, 4.)
    with pytest.raises(TimeoutError, match="one complete"):
        budget.fresh_budget(result, result, result, baseline, 1.)


def prepare(root, **changes):
    (root / "orchestration").mkdir()
    value = {"version": campaign.VERSION,
        "sources": {"numerical_experiment/picar_current_context/campaign.py": "frozen"},
        "protocol": {"max_hours": 24., "total": 1024, "initial_train_count": 3361,
            "initial_validation_count": 751, "assessment_replicas": 2,
            "representation": "four_visual_frames_shared_current_context",
            "lstm_state": "reconstructed_four_frame_window", "readiness_episodes": 24,
            "p95_limit_seconds": .95, "old_weight_reevaluation": False,
            "development_conditions": ["R", "A1", "A2", "H1", "H2"]}}
    (root / "orchestration/config.json").write_text(json.dumps(value))
    (root / "progress.json").write_text(json.dumps({"status": "paused",
        "charged_seconds": 3.8425*3600, "support_seconds": 630., **changes}))
    (root / "STOP").write_text("pause")
    return value


def test_resume_preserves_scientific_identity_and_publishes_write_once_receipt(tmp_path, monkeypatch):
    value = prepare(tmp_path)
    monkeypatch.setattr(config, "fingerprints", lambda: value["sources"])
    seen = []
    monkeypatch.setattr(budget, "build_runner", lambda c: (lambda *a, **k: seen.append((a, k)) or {}, "pass\n"))
    before = (tmp_path / "orchestration/config.json").read_bytes()
    with pytest.raises(ValueError, match="clear-stop"):
        budget.resume(tmp_path)
    assert not (tmp_path / "reporting").exists()
    budget.resume(tmp_path, clear_stop=True, offline=True)
    assert seen[0][0] == (tmp_path,) and seen[0][1]["resume"] and seen[0][1]["offline"]
    assert 630. <= seen[0][1]["support_seconds"] < 632.
    assert (tmp_path / "orchestration/config.json").read_bytes() == before
    assert not (tmp_path / "STOP").exists()
    directory = tmp_path / budget.PROTOCOL_DIRECTORY
    original = {p.name: p.read_bytes() for p in directory.iterdir()}
    note = json.loads(original["protocol.json"])
    assert note["absolute_ceiling_hours"] == 30. and note["required_assessment_replicas"] == 2
    assert not note["one_replica_fallback"]
    assert note["scientific_hard_stop_hours"] + note["closeout_reserve_hours"] == 30.
    budget.resume(tmp_path, clear_stop=True)
    assert original == {p.name: p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize("kind", ["source", "scope", "exhausted", "ledger", "support"])
def test_invalid_scope_sources_or_clock_never_starts(tmp_path, monkeypatch, kind):
    value = prepare(tmp_path, **({"charged_seconds": 29*3600} if kind == "exhausted" else
                                {"charged_seconds": float("nan")} if kind == "ledger" else {}))
    if kind == "scope":
        value["protocol"]["assessment_replicas"] = 1
        (tmp_path / "orchestration/config.json").write_text(json.dumps(value))
    monkeypatch.setattr(config, "fingerprints", lambda: {} if kind == "source" else value["sources"])
    monkeypatch.setattr(budget, "build_runner", lambda c: pytest.fail("must not start"))
    with pytest.raises(ValueError):
        budget.resume(tmp_path, clear_stop=True, support_seconds=-1 if kind == "support" else 0.)
    assert (tmp_path / "STOP").exists() and not (tmp_path / "reporting").exists()
