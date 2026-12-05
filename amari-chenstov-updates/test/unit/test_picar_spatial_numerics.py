import torch
import pytest
from torch import nn

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_spatial_student.model import SpatialStudent
from numerical_experiment.picar_spatial_student.numerics import distill


class Encoder(nn.Module):
    hidden_size = 84
    context_length = 4


def dataset():
    generator = torch.Generator().manual_seed(901)
    return [{"id": str(i), "episode_id": f"ep:{i//3}", "origin": "new", "validation": i >= 6,
             "semantic": torch.randn(1, 1+i%4, 84, generator=generator),
             "controls": torch.randn(1, 1+i%4, 4, generator=generator),
             "elapsed": torch.ones(1, 1+i%4, 1),
             "teacher_probabilities": torch.nn.functional.one_hot(torch.tensor(i%3), 8).float()}
            for i in range(9)]


def test_resume_preserves_fit_and_counts_unique_data(tmp_path):
    rows = dataset()
    with RunStore(tmp_path/"reference", {"test": 1}, checkpoint_policy="journal-v1") as store:
        distill(SpatialStudent(Encoder()), rows, store, lambda: None, max_epochs=2)
        expected = store.load_checkpoint(trusted=True)
    with pytest.raises(InterruptedError):
        with RunStore(tmp_path/"resumed", {"test": 1}, checkpoint_policy="journal-v1") as store:
            calls = []
            def stop():
                calls.append(1)
                if len(calls) == 2:
                    raise InterruptedError("simulated interruption")
            distill(SpatialStudent(Encoder()), rows, store, stop, max_epochs=2)
    with RunStore(tmp_path/"resumed", {"test": 1}, resume=True, checkpoint_policy="journal-v1") as store:
        result = distill(SpatialStudent(Encoder()), rows, store, lambda: None, max_epochs=2)
        actual = store.load_checkpoint(trusted=True)
    assert result["train_count"] == 6
    assert result["exposures"] == 12
    assert actual["curves"] == expected["curves"]
    assert actual["identity"] == expected["identity"]
    for key, value in expected["parameters"].items():
        torch.testing.assert_close(actual["parameters"][key], value, rtol=0, atol=0)
    assert all(not torch.count_nonzero(value) for key, value in actual["parameters"].items()
               if key.endswith(".stm.B"))
