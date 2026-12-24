"""Fast scalar-only Plan 20 inference contracts."""

from copy import deepcopy
import json
import math

import numpy as np
import pytest

from mnist_experiment.variance_governor import analysis as a


def record(policy, replica=0, *, partition="confirmation", risk=None):
    risks = {"A": [16., 14., 12., 10., 8.], "B": [16., 13., 10., 8., 6.],
             "C": [16., 11., 8., 6., 5.], "D": [16., 10., 6., 4., 3.],
             "Dense": [16., 12., 8., 6., 4.]}
    risk = risk or risks[policy]
    metrics = [dict(n=n, observations=n*4, learning_seconds=float(n)*(1.5 if policy == "D" else 1.),
                    novel_mse=v, base_mse=(2+n*.01)**2, novel_accuracy1=.5, base_accuracy1=.6)
               for n, v in enumerate(risk)]
    return dict(protocol=a.PROTOCOL, schema_version=1, policy=policy, replica=replica,
                partition=partition, plan_hash=f"{partition}-{replica}",
                ceiling=.3 if policy in ("C", "D", "Dense") else None,
                target=len(risk)-1, novel_auc=float(np.mean(risk[1:])),
                base_auc=float(np.mean([m["base_mse"] for m in metrics[1:]])),
                frozen_base_mse=4., frozen_novel_mse=risk[0],
                learning_seconds=metrics[-1]["learning_seconds"], active_seconds=.5,
                metrics=metrics, fits=[])


def records(n=3):
    return [record(p, r) for r in range(n) for p in a.POLICIES]


def test_empty_is_json_safe_and_sparse_pairs_have_no_intervals():
    result = a.analyze([], draws=10, partial=True)
    assert result["n_records"] == 0 and result["curves"] == {}
    assert result["contrasts"]["B->D"]["n_pairs"] == 0
    result = a.analyze(records(1), draws=10)
    primary = result["contrasts"]["B->D"]
    assert primary["auc_gain"]["mean"] == 3.5
    assert primary["auc_gain"]["ci"] is None
    assert primary["efficiency"]["bootstrap"]["ci"] is None
    json.dumps(result, allow_nan=False)


def test_student_interval_uses_replica_count_not_checkpoints_or_draws():
    interval = a.paired_interval([1., 2., 3.])
    assert interval["ci"] == pytest.approx([2-4.302653/math.sqrt(3), 2+4.302653/math.sqrt(3)])
    assert interval["n_pairs"] == 3 and interval["favorable_replicas"] == 3
    for n in (0, 1, 2):
        assert a.paired_interval(list(range(n)))["ci"] is None
    result = a.analyze(records(), draws=10)
    assert all(v["auc_gain"]["n_pairs"] == 3 for v in result["contrasts"].values())


def test_partial_intersections_are_contrast_specific_and_dense_is_optional():
    rows = [r for r in records() if not (r["replica"] == 2 and r["policy"] in ("C", "D", "Dense"))]
    result = a.analyze(rows, draws=10, partial=True)
    assert result["contrasts"]["A->B"]["n_pairs"] == 3
    assert result["contrasts"]["B->D"]["n_pairs"] == 2
    assert result["contrasts"]["B->D"]["parent_only"] == [2]
    with pytest.raises(ValueError, match="partial=True"):
        a.analyze(rows, draws=10)
    assert a.analyze([r for r in records() if r["policy"] != "Dense"], draws=10)["contrasts"]["B->Dense"]["n_pairs"] == 0


@pytest.mark.parametrize("kind", ["protocol", "summary", "missing", "clock", "plan", "initial", "duplicate", "nonfinite"])
def test_corruption_is_never_silently_dropped_in_partial_views(kind):
    rows = records(1)
    bad = rows[1]
    if kind == "protocol":
        bad["protocol"] = "legacy"
    elif kind == "summary":
        bad["novel_auc"] += 1
    elif kind == "missing":
        bad["metrics"].pop(2)
    elif kind == "clock":
        bad["metrics"][2]["observations"] += 1
    elif kind == "plan":
        bad["plan_hash"] = "different"
    elif kind == "initial":
        bad["frozen_base_mse"] = bad["metrics"][0]["base_mse"] = 5.
    elif kind == "duplicate":
        rows.append(deepcopy(bad))
    else:
        bad["metrics"][1]["novel_mse"] = float("nan")
    with pytest.raises(ValueError):
        a.analyze(rows, draws=10, partial=True)


def test_last_sustained_crossing_and_unsupported_statuses():
    point = a.crossing([10., 6., 9., 6., 5.], 7.)
    assert point["status"] == "valid" and point["multiple_crossings"]
    assert point["matching_budget"] == pytest.approx(2+2/3)
    assert a.crossing([6., 5., 4.], 7.)["status"] == "target_already_met_at_initialization"
    assert a.crossing([10., 6., 8.], 7.)["status"] == "target_not_reached_at_observed_endpoint"
    assert a.crossing([10., 4., 3.], 8.)["status"] == "crossing_below_first_post_observation_checkpoint"


def test_unsupported_bootstrap_draws_withhold_inverse_ci_without_discarding_draws():
    rows = []
    for r in range(3):
        rows.append(record("B", r))
        rows.append(record("D", r, risk=[16., 10., 6., 4., 12. if r == 2 else 2.]))
    value = a.analyze(rows, draws=100, seed=17, partial=True)["efficiency"]["B->D"]
    assert value["point"]["status"] == "valid"
    assert value["bootstrap"]["invalid"] > 0
    assert sum(value["bootstrap"]["statuses"].values()) == 100
    assert value["bootstrap"]["ci"] is None
    assert not value["qualified_saving"]


def test_efficiency_inverts_mean_risk_and_keeps_common_a_reference():
    result = a.analyze(records(), draws=20, seed=5)
    point = result["efficiency"]["B->D"]["point"]
    assert point["matching_budget"] == 2.
    assert point["f"] == .5 and point["q"] == .75
    assert point["S"] == pytest.approx(2/3)
    assert set(result["efficiency"]) == {"B->D", "A->C", "A->B", "A->D"}
    assert result == a.analyze(list(reversed(records())), draws=20, seed=5)


def test_development_is_not_pooled_with_fresh_evidence():
    rows = records(1) + [record(p, partition="development") for p in a.POLICIES]
    result = a.analyze(rows, draws=10)
    assert result["n_records"] == 5
    assert result["development"]["4"]["n_records"] == 5
    assert result["contrasts"]["B->D"]["n_pairs"] == 1
