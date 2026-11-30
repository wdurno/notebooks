"""Development-only review is pinned before any fresh-outcome inspection."""

import copy

import pytest

from numerical_experiment.picar_initialization_repair import campaign


def review():
    return {"schema_version": 1, "scope": "development_only_before_fresh",
            "approved_conditions": ["U"], "candidate_units": {"U": "u", "G": "g"},
            "reason": "G did not demonstrate usable instruction response",
            "language_probe": {"unit": "probe", "seal": "one"},
            "development_receipts": {"U": {"unit": "u", "seal": "one"},
                                     "G": {"unit": "g", "seal": "one"}}}


def test_review_retains_diagnostic_g_but_does_not_approve_its_handoff(monkeypatch):
    monkeypatch.setattr(campaign, "receipt", lambda path: {"unit": path, "seal": "one"})
    value = review()
    got = campaign.resolve_handoff_review(value)
    assert got == value and got is not value
    assert set(got["candidate_units"]) == {"U", "G"} and got["approved_conditions"] == ["U"]


@pytest.mark.parametrize("change", ["scope", "condition", "duplicate", "receipt"])
def test_invalid_or_unpinned_handoff_reviews_fail(monkeypatch, change):
    monkeypatch.setattr(campaign, "receipt", lambda path: {"unit": path, "seal": "one"})
    value = copy.deepcopy(review())
    if change == "scope":
        value["scope"] = "after_fresh"
    elif change == "condition":
        value["approved_conditions"] = ["I"]
    elif change == "duplicate":
        value["approved_conditions"] = ["U", "U"]
    else:
        value["language_probe"]["seal"] = "different"
    with pytest.raises(ValueError):
        campaign.resolve_handoff_review(value)
