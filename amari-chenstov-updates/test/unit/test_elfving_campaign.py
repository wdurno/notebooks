import math

import pytest

from mnist_experiment.elfving_representations import config
from mnist_experiment.elfving_representations.run import calibration_score


def path(arm, start, end, *, n=2, observations=12):
    return dict(arm=arm, strength=.1, replica=0, N=n, plan_hash="identical",
                init_seconds=1., metrics=[
                    dict(n=i, base_mse=(start if i == 0 else end)**2,
                         observations=observations*i, novel_mse=5-i)
                    for i in range(n+1)])


def test_calibration_uses_own_start_deterioration_and_common_budget():
    candidate, parent = path("F", 2., 2.08), path("A", 1., 1.08)
    result = calibration_score([candidate], {0: parent})
    assert result["violation"] == 0.
    assert result["absolute_old_gap"] == pytest.approx([1., 1.])
    assert result["retention_gap"] == pytest.approx([0., 0.])
    assert result["risk"] == 3.5
    with pytest.raises(ValueError, match="unpaired"):
        calibration_score([candidate], {0: path("A", 1., 1.08, observations=13)})


def test_declared_grid_online_settings():
    cfg = config.configuration()
    method = config.recipe(cfg)
    assert (cfg.reference_capacity, cfg.reference_replay, cfg.novel_count) == (32, 2, 100)
    assert (cfg.pi, cfg.archive_rank, cfg.init_epochs, cfg.init_size) == (.025, 64, 45, 3000)
    assert (method.ridge, method.capacity, method.replay_count) == (1., 32, 2)
    assert math.isclose(method.strength, 3.34056320604949)
