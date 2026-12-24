import ast
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from numerical_experiment import picar_current_context_budget35 as budget
from numerical_experiment.picar_current_context import campaign, config


MAX_HOURS = 24.


def run(charged):
    identity = {"protocol": {"max_hours": MAX_HOURS}}
    row = {"stage": "trajectory", "status": "running", "charged_seconds": charged, "max_hours": 30.0}

    def elapsed():
        return charged

    if elapsed() >= 29.0*3600:
        raise TimeoutError("closing")
    result = fresh_budget({}, {}, {}, {}, 30.0-elapsed()/3600-1.)
    return identity, row, result


def test_clock_extension_preserves_identity_and_reserves_one_hour(monkeypatch):
    received = []
    monkeypatch.setattr(budget.previous, "build_runner", lambda module: (run, inspect.getsource(run)))
    monkeypatch.setattr(budget, "fresh_budget", lambda *args: received.append(args[-1]) or {})
    updated, _ = budget.build_runner(campaign)
    identity, row, _ = updated(31*3600)
    assert identity["protocol"]["max_hours"] == 24.
    assert row["max_hours"] == 35. and received == [3.]
    with pytest.raises(TimeoutError, match="closing"):
        updated(34*3600)
    assert campaign.MAX_HOURS == config.MAX_HOURS == 24.


def test_actual_v4_ast_changes_only_three_operational_expressions():
    old, source = budget.previous.build_runner(campaign)
    new, changed = budget.build_runner(campaign)
    tree = ast.parse(changed)
    nodes = list(ast.walk(tree))
    display = next(n for n in nodes if isinstance(n, ast.Dict) and any(
        isinstance(k, ast.Constant) and k.value == "stage" for k in n.keys))
    index = next(i for i, k in enumerate(display.keys) if k.value == "max_hours")
    assert display.values[index].value == 35.
    display.values[index] = ast.Constant(30.)
    guard = next(n for n in nodes if isinstance(n, ast.Compare) and ast.dump(n.comparators[0]) ==
                 ast.dump(ast.parse("34.0*3600", mode="eval").body))
    guard.comparators[0] = ast.parse("29.0*3600", mode="eval").body
    allocation = next(n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                      and n.func.id == "fresh_budget")
    allocation.args[-1] = ast.parse("30.0-elapsed()/3600-1.", mode="eval").body
    assert ast.dump(ast.parse(source), include_attributes=False) == ast.dump(tree, include_attributes=False)
    for name in ("trajectory_type", "verify_allowance", "scoped_encoder_type", "MAX_HOURS"):
        assert new.__globals__[name] is old.__globals__[name]
    assert new.__globals__["fresh_budget"] is budget.fresh_budget


@pytest.mark.parametrize("old,new", [("29.0 * 3600", "28.0 * 3600"),
    ("30.0 - elapsed() / 3600 - 1.0", "30.0 - elapsed() / 3600 - 2.0"),
    ("'max_hours': 30.0", "'max_hours': 31.0")])
def test_runner_structural_drift_is_rejected(old, new):
    _, source = budget.previous.build_runner(campaign)
    assert old in source
    with pytest.raises(ValueError, match="structure changed|allocation clock|budget display"):
        budget.runner_source(source.replace(old, new))


def test_two_replica_guard_still_uses_the_same_cost_margin():
    row = {"active_seconds": 3600.}
    baseline = {"active_seconds": 300.}
    result = budget.fresh_budget(row, row, row, baseline, 8.)
    assert result["assessment_replicas"] == result["required_assessment_replicas"] == 2
    assert result["paired_seed_forecast_hours"] == pytest.approx((3+300/3600+.1)*1.15)
    assert result["operational_budget_version"] == budget.VERSION
    with pytest.raises(TimeoutError, match="two required"):
        budget.fresh_budget(row, row, row, baseline, 4.)


def prepare(root, monkeypatch, **changes):
    (root / "orchestration").mkdir()
    config_value = {"version": campaign.VERSION, "sources": {"frozen": "science"}}
    path = root / "orchestration/config.json"
    path.write_text(json.dumps(config_value))
    original = budget.original_budget
    previous = budget.previous
    old = root / original.PROTOCOL_DIRECTORY
    old.mkdir(parents=True)
    (old / "protocol.json").write_text(json.dumps({
        "version": original.VERSION, "absolute_ceiling_hours": 30.,
        "required_assessment_replicas": 2, "one_replica_fallback": False,
        "wrapper_sha256": hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest(),
        "original_config_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    recorded = root / previous.PROTOCOL_DIRECTORY
    recorded.mkdir(parents=True)
    source = inspect.getsource(run)
    (recorded / "protocol.json").write_text(json.dumps({
        "version": previous.VERSION, "wrapper_sha256": budget.PREVIOUS_SHA256,
        "runner_sha256": hashlib.sha256(source.encode()).hexdigest()}))
    (root / "progress.json").write_text(json.dumps({"status": "allocation_limited",
        "charged_seconds": 16.6*3600, "support_seconds": 2431., **changes}))
    (root / "STOP").write_text("pause")
    monkeypatch.setattr(config, "fingerprints", lambda: config_value["sources"])
    monkeypatch.setattr(previous, "build_runner", lambda module: (run, source))
    return path


def test_resume_publishes_separate_receipt_and_preserves_elapsed_time(tmp_path, monkeypatch):
    path = prepare(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(budget, "build_runner", lambda module:
                        (lambda *a, **k: seen.append((a, k)) or {}, "pass\n"))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="clear-stop"):
        budget.resume(tmp_path)
    budget.resume(tmp_path, clear_stop=True, offline=True)
    assert seen[0][0] == (tmp_path,) and seen[0][1]["resume"] and seen[0][1]["offline"]
    assert 2431. <= seen[0][1]["support_seconds"] < 2434.
    for p, value in before.items():
        if p.name != "STOP":
            assert p.read_bytes() == value
    assert path.read_bytes() == before[path]
    assert not (tmp_path / "STOP").exists()
    directory = tmp_path / budget.PROTOCOL_DIRECTORY
    published = {p.name: p.read_bytes() for p in directory.iterdir()}
    note = json.loads(published["protocol.json"])
    assert note["absolute_ceiling_hours"] == 35. and note["scientific_hard_stop_hours"] == 34.
    assert note["required_assessment_replicas"] == 2 and note["one_replica_fallback"] is False
    budget.resume(tmp_path, clear_stop=True)
    assert published == {p.name: p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize("changes", [{"charged_seconds": 34*3600},
    {"charged_seconds": float("nan")}, {"support_seconds": -1}])
def test_invalid_or_exhausted_ledger_cannot_start(tmp_path, monkeypatch, changes):
    prepare(tmp_path, monkeypatch, **changes)
    monkeypatch.setattr(budget, "build_runner", lambda module: pytest.fail("must not start"))
    with pytest.raises(ValueError, match="ledger|saved support"):
        budget.resume(tmp_path, clear_stop=True)
    assert (tmp_path / "STOP").exists()
    assert not (tmp_path / budget.PROTOCOL_DIRECTORY).exists()
