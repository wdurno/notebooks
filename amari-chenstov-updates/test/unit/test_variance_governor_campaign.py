"""Recovery and accounting contracts around the inherited grid transactions."""

import copy
import math
from pathlib import Path

import pytest
import torch

from mnist_experiment.fisher_memory.artifacts import Store, ImmutableError
from mnist_experiment.variance_governor.config import configuration, recipe
from mnist_experiment.variance_governor.runner import TreatmentStore, AccountingChartStore
from mnist_experiment.variance_governor.run import retention


def test_self_contained_task_and_treatment_only_recipe_changes():
    cfg=configuration()
    assert cfg.init_size==3000 and cfg.init_epochs==45 and cfg.archive_rank==64
    assert recipe(cfg,"A").mapping()==recipe(cfg,"C").mapping()
    assert recipe(cfg,"B").mapping()==recipe(cfg,"D").mapping()==recipe(cfg,"Dense").mapping()
    assert recipe(cfg,"A").strength==0 and recipe(cfg,"B").strength>0


def test_namespace_shares_assets_but_keeps_treatments_distinct(tmp_path):
    identity={"protocol":"test"}
    with Store(tmp_path,identity) as base:
        a=TreatmentStore(base,"A","A",None,1.)
        d=TreatmentStore(base,"D-v0p3","D",.3,1.)
        assert a.unit("assets-x")==d.unit("assets-x")
        assert a.unit("trajectory-x")!=d.unit("trajectory-x")
        d.begin("trajectory-x",{"kind":"grid_registration_trajectory"})
        state={"learner":{"theta":torch.arange(3.)},"next_segment":1,
               "fit_records":[],"retirements":[{"exposure":0}]}
        d.save_checkpoint("trajectory-x",state)
    with Store(tmp_path,identity,resume=True) as base:
        d=TreatmentStore(base,"D-v0p3","D",.3,1.)
        loaded=d.load_checkpoint("trajectory-x")
        assert loaded["next_segment"]==1 and loaded["retirements"]==[{"exposure":0}]
        torch.testing.assert_close(loaded["learner"]["theta"],state["learner"]["theta"])
        d.write_json("trajectory-x","result.json",{"valid":True})
        d.complete("trajectory-x")
        with pytest.raises(ImmutableError):
            d.save_checkpoint("trajectory-x",state)


def test_parent_forecast_is_charged_as_audit_not_online(tmp_path):
    with Store(tmp_path,{"protocol":"test"}) as base:
        wrapped=AccountingChartStore(TreatmentStore(base,"B","B",None,1.))
        wrapped.begin("trajectory-b",{})
        state=dict(fit_records=[dict(fit_seconds=4.,governor_forecast_seconds=1.5,observations=4)],
                   fit_seconds=4.,learning_seconds=5.,audit_seconds=0.,n=1,
                   rows=[dict(n=1,observations=4,learning_seconds=5.)])
        wrapped.save_checkpoint("trajectory-b",state)
        assert state["learning_seconds"]==3.5 and state["fit_seconds"]==2.5
        assert state["rows"][-1]["learning_seconds"]==3.5 and state["audit_seconds"]==1.5
        wrapped.save_checkpoint("trajectory-b",state)
        assert state["learning_seconds"]==3.5


def test_parent_instrumentation_preserves_previous_evaluation_clock(tmp_path):
    with Store(tmp_path,{"protocol":"test"}) as base:
        wrapped=AccountingChartStore(TreatmentStore(base,"B","B",None,1.))
        wrapped.begin("trajectory-b",{})
        state=dict(fit_records=[dict(fit_seconds=4.,governor_forecast_seconds=1.5,observations=4)],
                   fit_seconds=4.,learning_seconds=5.,audit_seconds=0.,n=0,
                   rows=[dict(n=0,observations=0,learning_seconds=0.)])
        wrapped.save_checkpoint("trajectory-b",state)
        assert state["rows"][-1]["learning_seconds"]==0.
        assert state["learning_seconds"]==3.5


@pytest.mark.parametrize("reload_between_updates", [False, True])
def test_parent_accounting_live_and_saved_agree_across_updates_and_reload(
        tmp_path, reload_between_updates):
    identity = {"protocol": "test"}
    unit = "trajectory-b"

    def assert_accounted(wrapped, live, updates):
        saved = wrapped.load_checkpoint(unit)
        expected = ((2.5, 3.5, 1.5), (7.75, 10.75, 2.25))[updates - 1]
        for state in (live, saved):
            assert tuple(state[key] for key in (
                "fit_seconds", "learning_seconds", "audit_seconds")) == expected
            assert state["learning_seconds"] + state["audit_seconds"] == (5., 13.)[updates - 1]
            assert [fit["fit_seconds"] for fit in state["fit_records"]] == [2.5, 5.25][:updates]
            assert all(fit["parent_measurement_accounted"] for fit in state["fit_records"])
            assert [row["learning_seconds"] for row in state["rows"]] == [0., 3.5, 10.75][:updates + 1]
            assert state["n"] == state["next_segment"] == updates
        return saved

    def second_update(wrapped, live):
        candidate = copy.deepcopy(live)
        candidate["fit_seconds"] += 6.
        candidate["learning_seconds"] += 8.
        candidate.update(n=2, next_segment=2)
        candidate["fit_records"].append(dict(
            fit_seconds=6., governor_forecast_seconds=.75, observations=8))
        candidate["rows"].append(dict(
            n=2, observations=8, learning_seconds=candidate["learning_seconds"]))
        wrapped.save_checkpoint(unit, candidate)
        assert_accounted(wrapped, candidate, 2)
        wrapped.save_checkpoint(unit, candidate)
        assert_accounted(wrapped, candidate, 2)
        return candidate

    with Store(tmp_path, identity) as base:
        wrapped = AccountingChartStore(TreatmentStore(base, "B", "B", None, 1.))
        wrapped.begin(unit, {})
        live = dict(learner={"archive_diagnostics": {"compression": {}}},
            fit_records=[dict(fit_seconds=4., governor_forecast_seconds=1.5, observations=4)],
            fit_seconds=4., learning_seconds=5., audit_seconds=0., n=1, next_segment=1,
            rows=[dict(n=0, observations=0, learning_seconds=0.),
                  dict(n=1, observations=4, learning_seconds=5.)])
        wrapped.save_checkpoint(unit, live)
        assert_accounted(wrapped, live, 1)
        wrapped.save_checkpoint(unit, live)
        assert_accounted(wrapped, live, 1)
        if not reload_between_updates:
            live = second_update(wrapped, live)

    with Store(tmp_path, identity, resume=True) as base:
        wrapped = AccountingChartStore(TreatmentStore(base, "B", "B", None, 1.))
        restored = assert_accounted(wrapped, live, 1 if reload_between_updates else 2)
        if reload_between_updates:
            live = second_update(wrapped, restored)
        assert_accounted(wrapped, live, 2)
        wrapped.save_checkpoint(unit, live)
        assert_accounted(wrapped, live, 2)

    with Store(tmp_path, identity, resume=True) as base:
        wrapped = AccountingChartStore(TreatmentStore(base, "B", "B", None, 1.))
        assert_accounted(wrapped, live, 2)


def test_initialization_observer_mutations_reach_live_and_saved_state_after_reload(tmp_path):
    identity = {"protocol": "test"}
    unit = "assets-initialization"
    received = []
    theta = torch.tensor([.2, -.4], dtype=torch.float64)

    def observe(name, state):
        assert name == unit
        received.append(state)
        state["observer_count"] += 1
        state.setdefault("initialization_history", []).append(dict(epoch=state["epoch"] + 1))

    def wrapped_store(base):
        treatment = TreatmentStore(base, "B", "B", None, 1.)
        treatment.initialization_observer = observe
        return AccountingChartStore(treatment)

    def assert_observed(wrapped, live, epochs):
        saved = wrapped.load_checkpoint(unit)
        for state in (live, saved):
            assert state["observer_count"] == epochs
            assert state["initialization_history"] == [dict(epoch=i) for i in range(1, epochs + 1)]
            torch.testing.assert_close(state["theta"], theta, rtol=0, atol=0)
        return saved

    with Store(tmp_path, identity) as base:
        wrapped = wrapped_store(base)
        wrapped.begin(unit, {})
        live = dict(stage="pretrain", epoch=0, observer_count=0, theta=theta.clone())
        assert "initialization_history" not in live
        wrapped.save_checkpoint(unit, live)
        assert len(received) == 1 and received[0] is live
        assert_observed(wrapped, live, 1)

    with Store(tmp_path, identity, resume=True) as base:
        wrapped = wrapped_store(base)
        restored = assert_observed(wrapped, live, 1)
        restored["epoch"] = 1
        wrapped.save_checkpoint(unit, restored)
        assert len(received) == 2 and received[1] is restored
        assert_observed(wrapped, restored, 2)
        trajectory = "trajectory-b"
        wrapped.begin(trajectory, {})
        wrapped.save_checkpoint(trajectory, dict(fit_records=[]))
        assert len(received) == 2

    with Store(tmp_path, identity, resume=True) as base:
        wrapped = wrapped_store(base)
        assert_observed(wrapped, restored, 2)
        assert len(received) == 2


def test_retention_averages_rooted_replica_risk():
    record={"metrics":[{"base_mse":1.},{"base_mse":4.},{"base_mse":9.}]}
    average,endpoint=retention(record)
    assert average==1.5 and endpoint==2.
