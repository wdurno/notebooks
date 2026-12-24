import pytest

from numerical_experiment.picar_stm_shape.metrics import budget_average, choose, correction_required


def summary(shape, value, old, seconds=1.):
    return {"unit_path": shape, "active_seconds": seconds,
            "settings": {"condition": shape, "shape": shape, "recipe": {}},
            "evaluations": [{"n": n, "acquired_count": n if n != 1024 else 1040,
                             "environment": e, "episodes": [
                                 {"panel_index": i, "task_return": old if e == "initial_A" else value}
                                 for i in range(8 if n in (0, 1024) else 4)]}
                            for n in (0, 256, 512, 768, 1024)
                            for e in ("initial_A", "final_A")]}


def test_area_uses_common_layouts_and_interpolates_overshoot():
    s = summary("H1", 3., 2.)
    for p in s["evaluations"]:
        for ep in p["episodes"][4:]:
            ep["task_return"] = 10000.
    assert budget_average(s, "final_A") == pytest.approx(3.)
    s["evaluations"][-1]["acquired_count"] = 1000
    with pytest.raises(ValueError, match="endpoint"):
        budget_average(s, "final_A")


def test_retention_matching_precedes_return_and_near_tie_prefers_smaller():
    results = [summary("R", 1., 0.), summary("H2", 100., -4.),
               summary("H1", 10., .5), summary("A1", 9.8, .2)]
    result = choose(results)
    assert result["selected_shape"] == "A1"
    assert result["retention_matched"]


def test_unmatched_selection_is_explicit_and_prefers_smallest_gap():
    result = choose([summary("R", 0., 0.), summary("H1", 100., -3.),
                     summary("A2", 1., 2.)])
    assert result["selected_shape"] == "A2"
    assert not result["retention_matched"]


def test_admitted_correction_survives_a_late_resume_before_fresh_work():
    unmatched = {"retention_matched": False}
    assert correction_required({}, unmatched, 10.)
    assert not correction_required({}, unmatched, 12.)
    assert correction_required({"correction_run": True}, unmatched, 21.)
    assert not correction_required({}, {"retention_matched": True}, 10.)
