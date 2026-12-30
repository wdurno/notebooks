import numpy as np
import pytest

from numerical_experiment.picar_benchmark.analysis import (
    ArmScores,
    BlockContrast,
    LowerTest,
    MatchedStart,
    TaskScores,
    block_contrasts,
    estimate_variance,
    fixed_sequence,
    normal_block_count,
    operating_characteristics,
    optimal_starts,
    rare_event_upper_bound,
    resample_design,
    summarize_blocks,
)


def _block(i, m, full, short):
    arms = ArmScores(m, full, short)
    return BlockContrast(str(i), TaskScores("near", 12, arms), TaskScores("left", 12, arms))


def test_pairing_weights_tasks_then_owners_and_reports_raw_means():
    starts = [MatchedStart("one", "distance", "near", str(i), ArmScores(1, 1, 0))
              for i in range(3)]
    # An unusable challenger policy scores zero on its prespecified starts.
    starts.extend([
        MatchedStart("one", "passage", "left", "x", ArmScores(0, 1, 1)),
        MatchedStart("two", "distance", "far", "x", ArmScores(0, 1, 0)),
        MatchedStart("two", "passage", "left", "x", ArmScores(0, 0, 0)),
    ])
    roster = [(r.block_id, r.task, r.start_id) for r in starts]
    one, two = block_contrasts(reversed(starts), expected_starts=roster)
    assert one.distance.starts == 3
    assert one.scores == ArmScores(0.5, 1, 0.5)
    assert (one.scores.d, one.scores.g, one.scores.incumbent_gain) == (-0.5, 0, 0.5)
    means, per_convention = summarize_blocks([one, two])
    assert means.blocks == 2
    assert means.scores == ArmScores(0.25, 0.75, 0.25)
    assert per_convention["passage", "left"].blocks == 2
    assert per_convention["distance", "far"].scores == ArmScores(0, 1, 0)
    with pytest.raises(ValueError, match="roster"):
        block_contrasts(starts[:-2], expected_starts=roster)
    with pytest.raises(ValueError, match="duplicate"):
        block_contrasts(starts + starts[:1])
    with pytest.raises(ValueError, match="unique blocks"):
        summarize_blocks([one, one])


@pytest.mark.parametrize("start, message", [
    (MatchedStart("x", "passage", "far", "2", ArmScores(0, 1, 0)), "convention"),
    (MatchedStart("x", "passage", "left", "2", ArmScores(None, 1, 0)), "binary"),
    (MatchedStart("x", "distance", "far", "2", ArmScores(0, 1, 0)), "both primary tasks"),
])
def test_incomplete_or_invalid_scores_are_not_failures(start, message):
    rows = [MatchedStart("x", "distance", "near", "1", ArmScores(0, 1, 0)), start]
    with pytest.raises(ValueError, match=message):
        block_contrasts(rows)


def test_fixed_sequence_clear_benefit_and_practical_veto():
    blocks = [_block(i, 0.85 + i % 3 * 0.02, 0.9, 0.7) for i in range(24)]
    result = fixed_sequence(blocks, practical_eligible=True)
    assert result.passed
    assert result.noninferiority.estimate == pytest.approx(-0.03)
    # Eight observations each at -0.05, -0.03 and -0.01; 23 t degrees of freedom.
    expected_lower = -0.03 - 1.713871528 * (16 * 0.02**2 / (23 * 24))**0.5
    assert result.noninferiority.lower == pytest.approx(expected_lower)
    assert result.noninferiority.threshold == -0.05
    assert result.benefit.estimate == pytest.approx(0.17)
    vetoed = fixed_sequence(blocks, practical_eligible=False)
    assert not vetoed.passed and vetoed.noninferiority is vetoed.benefit is None


def test_fixed_sequence_stops_at_failed_noninferiority():
    blocks = [_block(i, 0.8 + i % 2 * 0.04, 0.9, 0.6) for i in range(20)]
    result = fixed_sequence(blocks, practical_eligible=True)
    assert not result.noninferiority.passed
    assert result.benefit is None
    assert not result.passed


def test_equal_short_performance_and_saturation_do_not_establish_benefit():
    equal = [_block(i, 0.85 + i % 2 * 0.02, 0.87, 0.85 + i % 2 * 0.02) for i in range(20)]
    result = fixed_sequence(equal, practical_eligible=True)
    assert result.noninferiority.passed
    assert result.benefit.estimate == 0 and result.benefit.lower is None
    assert not result.passed
    saturated = fixed_sequence([_block(i, 1, 1, 1) for i in range(36)], practical_eligible=True)
    assert saturated.noninferiority.lower is None
    assert saturated.benefit is None and not saturated.passed


def test_imprecise_positive_estimates_and_strict_boundaries():
    blocks = [_block(0, 0.5, 0.8, 0.7), _block(1, 1, 0.65, 0.6)]
    result = fixed_sequence(blocks, practical_eligible=True)
    assert result.noninferiority.estimate > 0
    assert not result.noninferiority.passed and result.benefit is None
    assert not LowerTest(0.1, -0.05, -0.05).passed
    assert not LowerTest(0.1, 0.0, 0.0).passed
    with pytest.raises(ValueError, match="duplicate"):
        fixed_sequence([blocks[0]] * 2, practical_eligible=True)
    with pytest.raises(ValueError, match="at least two"):
        fixed_sequence(blocks[:1], practical_eligible=True)


def test_bounded_alternative_handles_constant_effects_without_certainty():
    blocks = [_block(i, 0.9, 0.7, 0.6) for i in range(100)]
    result = fixed_sequence(blocks, practical_eligible=True, method="hoeffding")
    assert result.passed
    assert 0 < result.benefit.lower < result.benefit.estimate


@pytest.mark.parametrize("method", ["bounded", "any"])
def test_rare_event_zero_uses_histories_not_attempt_count(method):
    upper = rare_event_upper_bound([(0, 1), (0, 100_000)] * 18, method=method)
    assert upper == pytest.approx(1 - 0.05 ** (1 / 36))
    assert upper > 0.05
    assert rare_event_upper_bound([(0, 1)] * 300, method=method) < 0.01
    assert rare_event_upper_bound([(2, 2)] * 10, method=method) == 1


def test_rare_event_options_have_different_estimands_and_reject_bad_counts():
    counts = [(1, 100), (0, 1)] * 18
    bounded = rare_event_upper_bound(counts)
    incidence = rare_event_upper_bound(counts, method="any")
    assert 0.005 < bounded < incidence < 1
    assert rare_event_upper_bound([(1, 1), (0, 100)] * 18, method="any") == incidence
    assert rare_event_upper_bound([(1, 1), (0, 100)] * 18) > bounded
    for bad_counts in [[], [(0, 0)], [(2, 1)], [(-1, 3)], [(0.5, 1)]]:
        with pytest.raises(ValueError, match="denominators"):
            rare_event_upper_bound(bad_counts)


def _panel(block, near_far, left_right, values, *, cluster=True):
    return [MatchedStart(block, task, setting, f"{task}-{i}", ArmScores(m, 0, 0),
                         str(i) if cluster else None)
            for task, setting in [("distance", near_far), ("passage", left_right)]
            for i, m in enumerate(values)]


def test_variance_subtracts_paired_room_noise_and_preserves_negative_residual():
    clustered = _panel("a", "near", "left", [0, 1]) + _panel("b", "far", "right", [0, 1])
    estimate = estimate_variance(clustered, contrast="g")
    assert estimate.observed == 0
    assert estimate.finite_test_noise == pytest.approx(0.25)
    assert estimate.between_history == pytest.approx(-0.25)
    assert estimate.within_start == pytest.approx(1.0)
    independent = (_panel("a", "near", "left", [0, 1], cluster=False)
                   + _panel("b", "far", "right", [0, 1], cluster=False))
    assert estimate_variance(independent).finite_test_noise == pytest.approx(0.125)
    assert optimal_starts(training_cost=100, start_cost=1,
                          between_history=estimate.between_history,
                          within_start=estimate.within_start) is None
    assert optimal_starts(training_cost=100, start_cost=1,
                          between_history=0.01, within_start=1) == pytest.approx(100)
    with pytest.raises(ValueError, match="two rooms"):
        estimate_variance(_panel("a", "near", "left", [1]))


def test_normal_guide_stress_sds_round_up_to_owner_balance():
    assert [normal_block_count(sd) for sd in (0.05, 0.10, 0.15, 0.20)] == [10, 36, 78, 138]


def test_pilot_resampling_preserves_owner_balance_and_joint_room_outcomes():
    owners = [("near", "left"), ("near", "right"), ("far", "left"), ("far", "right")]
    panel = [row for i, owner in enumerate(owners) for row in _panel(str(i), *owner, [0, 1])]
    options = dict(blocks=6, rooms_per_composition={(1, 1): 1}, repetitions=50, seed=24)
    draws = resample_design(panel, **options)
    shuffled = resample_design(reversed(panel), **options)
    np.testing.assert_array_equal(draws.block_ids, shuffled.block_ids)
    np.testing.assert_array_equal(draws.contrasts, shuffled.contrasts)
    assert draws.contrasts.shape == (50, 6, 2)
    near = np.isin(draws.block_ids, ["0", "1"])
    left = np.isin(draws.block_ids, ["0", "2"])
    assert np.all(near.sum(axis=1) == 3) and np.all(left.sum(axis=1) == 3)
    assert set(draws.contrasts.ravel()) == {0, 1}
    np.testing.assert_array_equal(draws.contrasts[..., 0], draws.contrasts[..., 1])
    doubled = resample_design(panel, **(options | {"rooms_per_composition": {(1, 1): 2}}))
    assert set(doubled.contrasts.ravel()) == {0, 0.5, 1}
    with pytest.raises(ValueError, match="all four"):
        resample_design(panel[:4], **options)


def test_simulation_reports_each_null_boundary_power_and_whole_rule_separately():
    rng = np.random.default_rng(24)

    def simulate(rates, practical=True):
        scores = rng.binomial(100, rates, size=(4000, 36, 3)) / 100
        contrasts = scores[..., :1] - scores[..., 1:]
        return operating_characteristics(contrasts, practical_eligible=practical)

    d_null = simulate([0.80, 0.85, 0.70])
    assert 0.035 < d_null.d_rejection < 0.065
    assert d_null.g_marginal_rejection > 0.95
    assert d_null.sequence_pass <= d_null.d_rejection
    g_null = simulate([0.85, 0.85, 0.85])
    assert 0.035 < g_null.g_marginal_rejection < 0.065
    assert 0.035 < g_null.sequence_pass < 0.065
    power = simulate([0.85, 0.85, 0.80], practical=np.arange(4000) % 2 == 0)
    assert power.d_rejection > 0.90 and power.g_marginal_rejection > 0.90
    assert power.sequence_pass > 0.90
    assert 0.45 < power.whole_rule_pass <= 0.50


def test_simulated_near_zero_and_failed_fits_cannot_yield_degenerate_t_claims():
    contrasts = np.zeros((10, 36, 2))
    contrasts[0, 0, :] = -1  # One failed challenger fit remains a complete paired block.
    results = operating_characteristics(contrasts, practical_eligible=True)
    assert results.repetitions == 10
    assert results.d_rejection == results.g_marginal_rejection == results.whole_rule_pass == 0
