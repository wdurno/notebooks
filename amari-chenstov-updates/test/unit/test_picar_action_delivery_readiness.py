from numerical_experiment.picar_action_delivery.readiness import summarize


def episodes():
    return [{"runtime_rows": [{"fallback": "startup", "full_service_seconds": None},
                              *[{"fallback": None, "full_service_seconds": .7} for _ in range(20)]]}
            for _ in range(24)]


def test_sustained_readiness_counts_physical_intervals_and_excludes_startup():
    result = summarize(episodes())
    assert result["passed"]
    assert result["nonstartup_intervals"] == 480
    assert result["service_samples"] == 480
    assert result["fallback_fraction"] == 0


def test_bad_tail_or_missing_service_cannot_pass_even_when_no_forced_stop_recorded():
    rows = episodes()
    for e in rows:
        e["runtime_rows"][-1]["full_service_seconds"] = 1.1
    assert not summarize(rows)["passed"]
    for e in rows:
        for r in e["runtime_rows"]:
            r["full_service_seconds"] = None
    assert not summarize(rows)["passed"]


def test_episode_reset_does_not_create_a_fictitious_cross_episode_failure_streak():
    rows = episodes()
    for e in rows:
        e["runtime_rows"][-1]["fallback"] = "inference_pending"
    result = summarize(rows)
    assert result["maximum_fallback_streak"] == 1
    assert not result["passed"]
    assert result["nonstartup_fallback_intervals"] == 24


def test_long_failure_streak_fails_independently_of_service_quantiles():
    rows = episodes()
    for r in rows[0]["runtime_rows"][-3:]:
        r["fallback"] = "inference_expired"
    assert not summarize(rows)["passed"]
    assert summarize(rows)["maximum_fallback_streak"] == 3
