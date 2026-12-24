import copy
import json

import pytest

from mnist_experiment.elfving_representations import PROTOCOL
from mnist_experiment.elfving_representations.analysis import analyze


def record(arm, replica=0, *, risk=None, old=None, partition="confirmation", strength=None,
           init=None, seconds=None, horizon=4):
    risk = risk if risk is not None else ([16, 10, 8, 6, 4] if arm == "A" else [12, 7, 4, 3, 3])
    old = old if old is not None else [2.25] * len(risk)
    seconds = seconds if seconds is not None else (2 if arm == "A" else 3)
    init = init if init is not None else (30 if arm == "A" else 60)
    plan = f"{partition}-{replica}"
    asset = f"{plan}-{arm}-{strength}"
    metrics = [dict(n=n, observations=5 * n, learning_seconds=seconds * n,
                    novel_mse=risk[n], base_mse=old[n] ** 2) for n in range(horizon + 1)]
    return dict(arm=arm, replica=replica, partition=partition, strength=strength, metrics=metrics,
                protocol=PROTOCOL, asset_id=asset, plan_hash=plan, init_seconds=init, layout_hash=f"arm-{arm}",
                summary=dict(protocol="grid-runner", target=horizon, novel_auc=sum(risk[1:horizon+1]) / horizon,
                             learning_seconds=metrics[-1]["learning_seconds"], valid=True,
                             asset_id=asset, plan_hash=plan, pairing_id=plan))


def test_different_starts_assets_and_fit_outputs_are_paired_and_costs_are_separate():
    records = []
    for i in range(3):
        a, e = record("A", i), record("E", i)
        a["fits"] = [dict(seed=12, selected_replay_ids=[1], fit_seconds=10)]
        e["fits"] = [dict(seed=12, selected_replay_ids=[1], fit_seconds=20)]
        records.extend([a, e])
    result = analyze(records, draws=12)
    json.dumps(result, allow_nan=False)
    c = result["contrasts"]["A->E"]
    assert c["replicas"] == [0, 1, 2]
    assert c["auc_gain"]["favorable_replicas"] == 3
    assert c["auc_gain"]["mean"] == 2.75
    assert c["initial_transfer"]["mean"] == 4
    assert c["improvement_difference"]["mean"] == -1.25
    assert c["auc_gain"]["ci"] == [2.75, 2.75]
    assert c["auc_gain"]["bootstrap_ci"] == [2.75, 2.75]
    e = c["efficiency"]
    p = e["point"]
    assert p["matching_budget"] == 2
    assert p["reference_self_crossing"]["matching_budget"] == 4
    assert p["incremental_grids_saved"] == 2
    assert (p["treatment_observations"], p["parent_observations"]) == (10, 20)
    assert (p["f"], p["q"], p["S"]) == pytest.approx((.5, .75, 2/3))
    assert p["deployment_time_ratio"] == pytest.approx((60 + 6) / (30 + 8))
    assert e["equal_budget_online_time_ratio"] == 1.5
    assert e["qualified_saving"]


def test_own_start_retention_and_fractional_match():
    a = record("A", old=[2.6, 2.6, 2.6, 2.6, 2.6])
    e = record("E", risk=[10, 8, 5, 3, 2], old=[2.05, 2.5, 2.6, 2.6, 2.55])
    c = analyze([a, e], draws=4)["contrasts"]["A->E"]
    p = c["efficiency"]["point"]
    assert p["matching_budget"] == 2.5
    assert p["treatment_observations"] == 12.5
    assert p["matched_old_rms_gap"] == 0
    assert p["matched_treatment_old_deterioration"] == pytest.approx(.55)
    assert p["matched_old_deterioration_gap"] == pytest.approx(.55)
    assert c["old_average_rms_gap"]["mean"] == pytest.approx(.5125)
    assert c["old_endpoint_rms_gap"]["mean"] == pytest.approx(.5)
    assert c["old_initial_absolute_rms_gap"]["mean"] == pytest.approx(-.55)
    assert c["absolute_old_gap_warning"]
    assert not c["efficiency"]["retention_within_working_tolerance"]
    assert c["auc_gain"]["ci"] is None


def test_gain_entirely_at_initialization_and_self_crossings():
    a = record("A", risk=[16, 12, 10, 8, 6])
    e = record("E", risk=[14, 10, 8, 6, 4])
    c = analyze([a, e], draws=2)["contrasts"]["A->E"]
    assert c["auc_gain"]["mean"] == c["initial_transfer"]["mean"] == 2
    assert c["improvement_difference"]["mean"] == 0
    a = record("A", risk=[16, 8, 4, 4, 4])
    e = record("E", risk=[15, 8, 4, 4, 4])
    point = analyze([a, e], draws=2)["efficiency"]["A->E"]
    assert point["point"]["f"] == .5
    assert point["point"]["incremental_grids_saved"] == 0
    assert not point["incremental_saving_positive"]


def test_failed_inverse_draws_not_dropped_and_zero_budget_is_not_efficiency():
    records = [record(arm, i, risk=[12, 7, 5, 4.2, 4.1] if arm == "E" and i == 0 else None)
               for i in range(3) for arm in "AE"]
    e = analyze(records, draws=200)["efficiency"]["A->E"]
    assert e["point"]["status"] == "valid"
    assert e["bootstrap"]["statuses"]["target_not_reached_at_observed_endpoint"] > 0
    assert e["bootstrap"]["ci"] is None
    assert not e["qualified_saving"]
    for curve, status, budget in (([4, 4, 4, 3, 2], "target_already_met_at_initialization", None),
                                  ([5, 3, 3, 3, 2], "crossing_below_first_post_observation_checkpoint", .5),
                                  ([8, 3, 6, 3, 2], "valid", 2 + 2/3)):
        p = analyze([record("A"), record("E", risk=curve)], draws=2)["efficiency"]["A->E"]["point"]
        assert p["status"] == status
        assert p["matching_budget"] == budget
        if status != "valid":
            assert p["S"] is None
        else:
            assert p["multiple_crossings"]


def test_partial_confirmation_and_development_are_kept_separate():
    dev = [record(a, partition="development", horizon=h, strength=s) for a, s, h in (
        ("A", None, 2), ("A", None, 4), ("F", .1, 2), ("F", 1., 2), ("F", .1, 4), ("G", .1, 2))]
    fresh = [record("A"), record("E"), record("E", 1), record("F", 2)]
    result = analyze([*dev, *fresh], draws=2)
    assert result["n_records"] == 4
    assert result["complete_blocks"] == []
    assert result["contrasts"]["A->E"]["treatment_only"] == [1]
    assert result["contrasts"]["A->F"]["n_pairs"] == 0
    assert set(result["development"]) == {"2", "4"}
    assert result["development"]["2"]["contrasts"]["G->F@0.1,None"]["n_pairs"] == 1
    assert "G->F@1.0,None" not in result["development"]["2"]["contrasts"]
    with pytest.raises(ValueError, match="incomplete A-G"):
        analyze([*dev, *fresh], partial=False, draws=2)
    assert analyze([record(a) for a in "ABCDEFG"], partial=False, draws=2)["complete_blocks"] == [0]


@pytest.mark.parametrize("fault,pattern", [
    ("asset", "reused fitted asset"), ("plan", "unpaired plan_hash"), ("clock", "unpaired total-grid"),
    ("summary", "summary disagrees"), ("schema", "incompatible schema"), ("duplicate", "duplicate"),
    ("checkpoint", "target disagrees"), ("fit inputs", "unpaired fit input"), ("data", "unpaired data_hash"),
])
def test_bad_records_rejected_even_when_partial(fault, pattern):
    a, e = record("A"), record("E")
    if fault == "asset":
        e["asset_id"] = e["summary"]["asset_id"] = a["asset_id"]
    elif fault == "plan":
        e["plan_hash"] = e["summary"]["plan_hash"] = "wrong"
    elif fault == "clock":
        e["metrics"][1]["observations"] += 1
    elif fault == "summary":
        e["summary"]["novel_auc"] += 1
    elif fault == "schema":
        e["summary"]["schema_version"] = 100
    elif fault == "checkpoint":
        e["metrics"].pop()
    elif fault == "fit inputs":
        a["fits"] = [dict(step=0, selected_replay_ids=[1])]
        e["fits"] = [dict(step=0, selected_replay_ids=[2])]
    elif fault == "data":
        a["data_hash"], e["data_hash"] = "1", "2"
    else:
        e = copy.deepcopy(a)
    with pytest.raises(ValueError, match=pattern):
        analyze([a, e], draws=2)
