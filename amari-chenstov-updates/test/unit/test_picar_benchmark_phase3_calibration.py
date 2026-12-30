from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_benchmark import campaign
from numerical_experiment.picar_benchmark.phase3_calibration import settings_bands


def sample(width, speed=0.):
    return SimpleNamespace(obs=SimpleNamespace(red_span=width), action=torch.tensor([0., speed]))


def test_settings_fit_uses_only_successful_zero_motion_demonstrations():
    episodes = [("near", True, [sample(.25)] * 5 + [sample(.1, .2)]),
                ("far", True, [sample(.13)] * 5), ("near", False, [sample(.09)] * 20)]
    config, evidence = settings_bands(episodes)
    assert evidence["successes"] == {"near": 1, "far": 1}
    assert evidence["stationary_rows"] == {"near": 5, "far": 5}
    assert evidence["median_width"] == {"near": .25, "far": .13}
    assert config.far_span[1] < config.near_span[0]


def test_settings_fit_holds_without_separated_clean_evidence():
    with pytest.raises(campaign.Held, match="lacks stationary"):
        settings_bands([("near", False, [sample(.25)] * 5), ("far", True, [sample(.13)] * 5)])
    with pytest.raises(campaign.Held, match="did not separate"):
        settings_bands([(key, True, [sample(.13)] * 5) for key in ("near", "far")])
