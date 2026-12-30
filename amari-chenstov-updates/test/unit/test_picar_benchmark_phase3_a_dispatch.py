from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from numerical_experiment.picar_benchmark import campaign, phase3_a_repair as repair, phase3_screen, storage


def measured(variant, **changes):
    return dict(variant=variant, backup=repair.BACKUPS[variant], cadence=4, initial=0., retained=.5,
                dock=.75, operational=True, provenance_ok=True, fd_hits=4, ewc_hits=4, seconds=100., **changes)


def context(tmp_path):
    return SimpleNamespace(root=tmp_path, guard=Mock(), status=Mock(), operation_is=Mock(),
                           events=SimpleNamespace(emit=Mock()),
                           recipe=replace(campaign.Recipe(), stage_hours=26.), past_hours=6., start=repair.time.monotonic())


@pytest.mark.parametrize("field,value", [("retained", 0.), ("operational", False),
                                        ("provenance_ok", False), ("fd_hits", 0), ("ewc_hits", 0)])
def test_admission_needs_each_scientific_and_operational_check(field, value):
    row = measured(0)
    row[field] = value
    assert not repair.eligible(row)


def test_failed_comparison_is_sealed_and_cannot_dispatch_on_resume(tmp_path, monkeypatch):
    c = context(tmp_path)
    monkeypatch.setattr(repair.protocol, "panel", lambda *_: (None, None))
    history = Mock(return_value={})
    monkeypatch.setattr(repair.phase3_screen, "history", history)
    monkeypatch.setattr(repair, "summarize", lambda _c, variant, _row: {**measured(variant), "retained": 0.})
    with pytest.raises(campaign.Held, match="six-block screen was not started"):
        repair.comparison(c, None, None)
    assert history.call_count == 2
    assert not storage.sealed(tmp_path, "a-repair-verdict", verify=True)["passed"]
    history.reset_mock()
    with pytest.raises(campaign.Held):
        repair.comparison(c, None, None)
    history.assert_not_called()


def test_passed_comparison_excludes_the_higher_score_with_bad_provenance(tmp_path, monkeypatch):
    c = context(tmp_path)
    monkeypatch.setattr(repair.protocol, "panel", lambda *_: (None, None))
    monkeypatch.setattr(repair.phase3_screen, "history", Mock(return_value={}))
    rows = [measured(0), {**measured(1), "retained": .9, "provenance_ok": False}]
    monkeypatch.setattr(repair, "summarize", lambda _c, variant, _row: rows[variant])
    result = repair.comparison(c, None, None)
    assert result["passed"] and result["selected_variant"] == 0


def test_execution_carries_the_passing_nominee_to_the_screen(tmp_path, monkeypatch):
    c = context(tmp_path)
    monkeypatch.setattr(repair, "inputs", lambda _: ("model", "agents", "previous"))
    monkeypatch.setattr(repair, "warmup", Mock())
    monkeypatch.setattr(repair, "preflight", Mock())
    monkeypatch.setattr(repair, "comparison", lambda *_: {"selected_variant": 1, "passed": True})
    monkeypatch.setattr(repair, "admission", lambda *_: {"passed": True})
    dispatch = Mock(return_value="screen done")
    monkeypatch.setattr(repair.phase3_screen, "screen", dispatch)
    assert repair.execute(c, preceding=2., start=6.) == "screen done"
    assert dispatch.call_args.kwargs["fixed_a"] == 1
    assert dispatch.call_args.kwargs["require_a_lift"]


def test_failed_comparison_stops_before_resource_admission_or_screen(tmp_path, monkeypatch):
    c = context(tmp_path)
    monkeypatch.setattr(repair, "inputs", lambda _: (None, None, None))
    monkeypatch.setattr(repair, "warmup", Mock())
    monkeypatch.setattr(repair, "preflight", Mock())
    monkeypatch.setattr(repair, "comparison", Mock(side_effect=campaign.Held("no learning")))
    admission, dispatch = Mock(), Mock()
    monkeypatch.setattr(repair, "admission", admission)
    monkeypatch.setattr(repair.phase3_screen, "screen", dispatch)
    with pytest.raises(campaign.Held, match="no learning"):
        repair.execute(c, preceding=2., start=6.)
    admission.assert_not_called()
    dispatch.assert_not_called()


def test_locked_nominee_cannot_change_after_the_repair_gate(tmp_path):
    with storage.unit(tmp_path, "phase3-locked-nominees") as pending:
        storage.write(pending / "summary.json", {"variants": {"A": 0}})
    with pytest.raises(RuntimeError, match="differs from its repair gate"):
        phase3_screen.tune(context(tmp_path), None, None, {}, fixed_a=1)


def test_prearm_warmup_uses_no_owner_data_updates_or_rng_draws(tmp_path):
    from numerical_experiment.picar_benchmark import foundation, incumbent
    from numerical_experiment.picar_benchmark.phase3_a_learner import RepairedIncumbent

    c = context(tmp_path)
    c.device = torch.device("cpu")
    c.recipe = replace(c.recipe, width=32, height=32)
    state = incumbent.create(123, c.device).state_dict()
    created = []

    def create(arm, tag, variant):
        assert (arm, tag) == ("A", "startup")
        agent = RepairedIncumbent(c.device, 123, state, backup=repair.BACKUPS[variant])
        created.append(agent)
        return agent

    model = foundation.Student(width=32, height=32).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    repair.warmup(c, model, SimpleNamespace(create=create))
    assert len(created) == 2
    assert all(agent.acquired == agent.fits == agent.learner.retired == 0 for agent in created)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    units = list((tmp_path / "units").glob("startup-warmup-*"))
    assert len(units) == 1
    receipt = storage.sealed(tmp_path, units[0].name, verify=True)
    assert receipt["acquired"] == receipt["optimizer_updates"] == 0
