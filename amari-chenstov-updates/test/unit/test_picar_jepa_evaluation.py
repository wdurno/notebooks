from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from numerical_experiment.picar_jepa.evaluation import (
    BRANCH_END_REASONS,
    CONTACT_KINDS,
    branch_case,
    compare_branch_scores,
    compare_probe_curves,
    first_sustained_crossing,
    nested_probe_order,
    probe_curves,
    score_branches,
)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _labels(x):
    angle = np.where(x < 0, -np.pi + .02, np.pi - .02)
    return np.column_stack((x > 0, angle, x + 5., x / 2 + 3., angle, x > 0))


def test_nested_draws_round_robin_unbalanced_layouts():
    layout = np.array(["a", "b", "a", "c", "a", "b", "a", "b"])
    order = nested_probe_order(layout, seed=93)
    np.testing.assert_array_equal(order, nested_probe_order(layout, seed=93))
    assert sorted(order) == list(range(len(layout)))
    assert set(layout[order[:3]]) == {"a", "b", "c"}
    assert set(layout[order[3:5]]) == {"a", "b"}
    assert set(layout[order[5:7]]) == {"a", "b"}


def test_probe_counts_wrapped_metrics_and_layout_pairing():
    x = np.array([-3., 3., -2., 2., -.9, 1., -1., .9])
    y = _labels(x)
    y[0, 2] = np.nan
    test_x = np.array([-2., 2., 2., 3., -2.])
    test_y = _labels(test_x)
    test_y[1:, 5] = np.nan
    test_y[0, 1] = np.pi - .01  # Different branch of the same angular neighborhood.
    result = probe_curves(x[:, None], y, [1, 2, 3, 4, 1, 2, 3, 4],
                          test_x[:, None], test_y, [5, 5, 5, 5, 6], budgets=(4, 8), seed=7,
                          test_visible=[1, 0, 1, 1, np.nan], test_difficulty=[0, 0, 0, 0, 1])
    early, row = result["rows"]
    assert row["indices"][:4] == early["indices"]
    assert row["distance"]["train_n"] == 7
    assert row["bearing"]["mae_deg"] < 4.
    assert row["bearing"]["visibility"]["unknown"]["n"] == 1
    assert row["distance"]["visibility"]["occluded"]["n"] == 1
    assert row["blocked"]["strata"]["fully_obstructed"]["n"] == 1
    assert row["contact3"]["n"] == 1 and row["contact3"]["auroc"] is None
    assert row["blocked"]["auroc"] == pytest.approx(1.)
    by_layout = row["blocked_by_layout"]
    assert by_layout["5"]["n"] == 4 and by_layout["6"]["n"] == 1
    assert row["blocked"]["log_loss"] == pytest.approx(np.mean([v["log_loss"] for v in by_layout.values()]))
    assert row["blocked"]["prevalence"] == pytest.approx(3 / 8)
    paired = compare_probe_curves(result, result, reference_budget=8, n_bootstrap=10)
    assert paired["mean_blocked_log_loss_difference"] == {"mean": 0., "ci95": [0., 0.], "layouts": 2}
    assert paired["crossing"]["candidate"]["status"] == "reached"
    json.dumps(result, allow_nan=False)


def test_probe_high_dimensional_and_test_only_changes():
    x = np.array([-1., -2., 2., 1., -2., -1., 1., 2.])
    tx = np.repeat(x[:, None], 24_000, axis=1)
    vx = np.repeat(np.array([[-1.], [1.], [2.]]), 24_000, axis=1)
    labels = _labels(np.array([-1., 1., 2.]))
    args = tx, _labels(x), np.arange(8)
    first = probe_curves(*args, vx, labels, [8, 9, 9], budgets=(8, 16))
    vx[1] = 1e6
    second = probe_curves(*args, vx, labels, [8, 9, 9], budgets=(8, 16))
    assert first["unavailable_budgets"] == [16]
    assert first["mean_blocked_log_loss"] is None
    assert first["rows"][0]["blocked_by_layout"]["8"] == second["rows"][0]["blocked_by_layout"]["8"]
    assert first["rows"][0]["blocked"]["log_loss"] < .05
    with pytest.raises(ValueError, match="disjoint"):
        probe_curves(*args, vx, labels, [7, 9, 9], budgets=(8,))


def test_exact_crossing_and_absent_fits():
    assert first_sustained_crossing((8, 16, 32, 64), (.3, .7, .5, .4), .5) == 32
    assert first_sustained_crossing((8, 16), (.3, None), .5) is None
    x = np.ones((4, 2))
    y = np.full((4, 6), np.nan)
    result = probe_curves(x, y, [1, 1, 2, 2], x, y, [3, 3, 4, 4], budgets=(4,))
    assert result["rows"][0]["blocked"]["log_loss"] is None
    assert compare_probe_curves(result, result, reference_budget=4)["crossing"]["candidate"]["status"] == (
        "uninformative reference")


class _Model(torch.nn.Module):
    def __init__(self, conditioned):
        super().__init__()
        self.conditioned = conditioned
        self.clock = []

    def encode(self, rgb):
        assert rgb.dtype == torch.uint8 and rgb.shape[-1] == 3
        return rgb[..., 0, 0, :1].float()

    def predict(self, z, action, dt):
        assert z.shape == (4, 3, 1) and action.shape == (4, 3, 4)
        self.clock.append(dt.cpu().numpy().copy())
        return z[:, -1] + action[:, -1, 3:] if self.conditioned else z[:, -1]


def _fake_case():
    action = np.zeros((4, 5, 4), np.float32)
    action[:, :, 3] = np.arange(1, 5)[:, None]
    images = np.zeros((4, 5, 1, 1, 3), dtype=np.uint8)
    images[..., 0] = (np.arange(1, 5)[:, None] * np.arange(1, 6)[None, :])[:, :, None, None]
    valid = np.ones((4, 5), dtype=bool)
    valid[3, 1:] = False
    images[3, 1:] = 250
    geometry = np.zeros((4, 5, 8))
    geometry[:, :, 0] = np.arange(4)[:, None] * .1
    return {"layout_seed": 43, "maneuver_seed": 4, "scenario": 0,
            "history_rgb": np.zeros((3, 1, 1, 3), dtype=np.uint8), "history_action": np.zeros((2, 4)),
            "history_dt": np.ones(2), "planned_action": action, "planned_dt": np.ones((4, 5)),
            "future_rgb": images, "future_valid": valid, "horizon_index": [0, 2, 4],
            "horizon_valid": valid[:, [0, 2, 4]], "future_geometry": geometry,
            "end_reason": [0, 0, 0, 2], "first_contact_by_horizon": [[0] * 3] * 3 + [[0, 2, 2]]}


def test_rollout_action_matching_mask_and_nominal_clock():
    case = _fake_case()
    model = _Model(conditioned=True)
    result = score_branches(model, [case], "cpu", n_bootstrap=10)
    assert model.training and len(model.clock) == 5 and all(np.all(times == 1) for times in model.clock)
    early, late = result["horizons"][1], result["horizons"][3]
    assert early["eligible_pairs"] == 6 and late["eligible_pairs"] == 3
    assert late["early_end_counts"]["collision"] == 1
    assert late["first_contact_counts"]["barrier"] == 1
    assert late["match"]["mean"] == 1. and late["no_motion_match"]["mean"] == .5
    assert late["physically_distinct_pairs"] == 3
    blind = score_branches(_Model(conditioned=False), [case], "cpu", n_bootstrap=10)
    assert all(r["match"]["mean"] == r["permuted_match"]["mean"] == .5 for r in blind["horizons"].values())
    paired = compare_branch_scores(result, blind, n_bootstrap=10)
    assert paired["horizons"][3] == {"mean": .5, "ci95": None, "layouts": 1, "eligible_pairs": 3}
    other = deepcopy(blind)
    other["cases"][0]["pair_valid"][0][0] = False
    with pytest.raises(ValueError, match="identical horizon validity"):
        compare_branch_scores(result, other, n_bootstrap=10)
    json.dumps(result, allow_nan=False)


def test_bullet_same_history_collision_and_reversal():
    pytest.importorskip("pybullet")
    case = branch_case(7, 1., 0, size=(32, 24), topdown=True)
    repeat = branch_case(7, 1., 0, size=(32, 24), topdown=True)
    assert case.keys() == repeat.keys()
    for key in case:
        np.testing.assert_array_equal(case[key], repeat[key], err_msg=key)
    assert case["history_rgb"].shape == (3, 24, 32, 3) and case["history_rgb"].dtype == np.uint8
    assert case["history_geometry"].shape == (3, 8)
    assert np.all(case["planned_dt"] == 1.)
    assert case["contact3_valid"] and case["contact3"] == 1
    assert case["planned_action"][3, 0, 3] < 0 and case["future_valid"][3].all()
    assert case["future_geometry"][3, 0, 0] < case["start_geometry"][0]
    assert case["future_geometry"][2, 0, 2] < case["start_geometry"][2] < case["future_geometry"][1, 0, 2]
    assert case["end_reason"][0] == BRANCH_END_REASONS.index("collision")
    assert case["first_contact_code"][0] == CONTACT_KINDS.index("barrier")
    assert not case["horizon_valid"][0, 1] and case["first_contact_by_horizon"][0, 1] > 0
    assert (case["future_t_s"][~case["future_valid"]] == -1.).all()
    assert not case["future_rgb"][~case["future_valid"]].any()
    assert case["terminal_rgb"][0].any() and case["terminal_t_s"][0] > case["history_t_s"][-1]
    assert all(np.asarray(value).dtype.kind in "biuf" for value in case.values())


def test_bullet_stuck_and_reacquisition_are_actual_states():
    pytest.importorskip("pybullet")
    stuck = branch_case(7, 1., 1, size=(32, 24))
    reacquired = branch_case(7, 1., 2, size=(32, 24))
    assert stuck["scenario"] == 1 and stuck["first_contact_s"][3] == 0
    assert not stuck["contact3_valid"] and stuck["future_valid"][3, 0]
    assert stuck["future_geometry"][3, 0, 5] > stuck["start_geometry"][5]
    assert reacquired["scenario"] == 2 and reacquired["start_geometry"][-1] == 1.
