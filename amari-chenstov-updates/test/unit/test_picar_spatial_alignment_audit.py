import torch

from numerical_experiment.picar_spatial_alignment_audit import steering_errors
from src.robotics.actions import Calibration


def test_signed_error_uses_physical_probability_weighted_controls(monkeypatch):
    monkeypatch.setattr("numerical_experiment.picar_spatial_alignment_audit.predictions",
                        lambda model, rows: torch.full((len(rows), 8), -torch.log(torch.tensor(8.))))
    rows = [{"semantic": torch.zeros(1, 1, 7), "validation": validation,
             "teacher_probabilities": torch.nn.functional.one_hot(torch.tensor(direction), 8).float()}
            for validation in (False, True) for direction in range(3)]
    actual = steering_errors(None, rows)
    calibration = Calibration()
    for row in actual:
        direction = ("left", "right", "straight").index(row["group"])
        expected = -calibration.map_distribution([float(i == direction) for i in range(8)]).steering_rad
        assert row["count"] == 1
        assert abs(row["steering_error_mean"]-expected) < 1e-6

