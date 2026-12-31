import numpy as np

from mathematical_art.living_exhibit import diagonal_stats, qualify, retention


def test_readout_separates_interior_whole_grid_and_missing_measurements():
    u, v = np.meshgrid(np.arange(3.), np.arange(3.))
    pts = np.stack((u, v, np.zeros_like(u)), axis=-1)
    eligible = np.array([[True, False], [True, False]])
    cells = np.array([[True, True], [False, True]])
    lengths = np.sqrt(2)*np.array([[2., 1.], [100., 1.]])
    inside, whole, errors = diagonal_stats(pts, lengths, eligible, cells)
    assert inside == {"median": .5, "p95": .5, "valid": 1, "eligible": 2}
    assert whole["valid"] == 3 and whole["median"] == 0
    assert np.isnan(errors).sum() == 3
    none, _, _ = diagonal_stats(pts, lengths, eligible, np.zeros_like(cells))
    assert none["median"] is None and none["p95"] is None and none["valid"] == 0


def test_fluid_label_requires_all_three_checks_in_both_banks_at_same_ticks():
    gold = np.stack((np.arange(10.), np.zeros(10)), axis=-1)
    paths = {k: [gold.copy(), gold.copy()] for k in ("coarse", "medium", "fine", "repeat")}
    assert qualify(gold, gold, paths, expected_ticks=9)["qualified"]
    paths["fine"][1][1:, 1] += 2.
    assert not qualify(gold, gold, paths, expected_ticks=9)["qualified"]
    paths = {k: [gold[:-1], gold[:-1]] for k in paths}
    assert not qualify(gold, gold, paths, expected_ticks=9)["qualified"]
    del paths["repeat"]
    assert not qualify(gold, gold, paths, expected_ticks=8)["qualified"]


def test_actual_path_retention_uses_full_predictions_and_never_changes_trace():
    path = np.array([[0., 0.], [1., 0.], [1., 1.]])
    assert retention(path, np.eye(2)[:, :1]) == {"offsets": 1/3, "steps": .5}
