import hashlib

import pytest
import torch

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_alignment_coverage.model import CoverageStudent
from numerical_experiment.picar_alignment_coverage.numerics import distill, fit_critics, initial_fisher
from numerical_experiment.picar_alignment_coverage.data import head_features
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_current_context.data import CurrentContextRows


def fixture(root):
    rows = CurrentContextRows(root, writable=True)
    generator = torch.Generator().manual_seed(92)
    records = []
    for i in range(6):
        frames = []
        for j in range(2):
            visual = rows.put(hashlib.sha256(f"v:{i}:{j}".encode()).hexdigest(),
                              torch.randn(2, 8, generator=generator))
            context = rows.put(hashlib.sha256(f"c:{i}:{j}".encode()).hexdigest(),
                               torch.randn(8, generator=generator))
            frames.append({"visual": visual, "context": context})
        records.append({"id": str(i), "episode_id": f"ep:{i}", "validation": i >= 3,
            "rows": frames, "next_rows": frames, "grid": [1, 2],
            "controls": torch.zeros(1, 2, 4), "elapsed": torch.ones(1, 2, 1),
            "next_controls": torch.zeros(1, 2, 4), "next_elapsed": torch.ones(1, 2, 1),
            "teacher_probabilities": torch.nn.functional.one_hot(torch.tensor(i % 3), 8).float(),
            "guided": bool(i % 2), "action": torch.zeros(7), "reward": torch.tensor(.01),
            "discount": torch.tensor(.98), "return": torch.tensor(.1), "arrival": i, "visits": 0})
    return records, rows


def student():
    encoder = torch.nn.Module()
    encoder.hidden_size = 8
    return CoverageStudent(encoder)


def test_shared_context_fit_resumes_at_exact_accepted_minibatch(tmp_path):
    records, tensors = fixture(tmp_path/"tensors")
    with RunStore(tmp_path/"reference", {"test": 1}, checkpoint_policy="journal-v1") as store:
        distill(student(), records, tensors, store, lambda: None, max_epochs=2)
        expected = store.load_checkpoint(trusted=True)
    with pytest.raises(InterruptedError):
        with RunStore(tmp_path/"resume", {"test": 1}, checkpoint_policy="journal-v1") as store:
            def stop():
                if store.load_checkpoint(trusted=True)["cursor"]:
                    raise InterruptedError("test interruption")
            distill(student(), records, tensors, store, stop, max_epochs=2)
    with RunStore(tmp_path/"resume", {"test": 1}, resume=True, checkpoint_policy="journal-v1") as store:
        result = distill(student(), records, tensors, store, lambda: None, max_epochs=2)
        actual = store.load_checkpoint(trusted=True)
    assert result["train_count"] == 3 and result["validation_count"] == 3
    assert actual["curves"] == expected["curves"]
    for name, value in expected["parameters"].items():
        torch.testing.assert_close(actual["parameters"][name], value, rtol=0, atol=0)


def test_new_feature_critic_and_uniform_fisher_pipeline(tmp_path):
    records, tensors = fixture(tmp_path/"tensors")
    model = student()
    with RunStore(tmp_path/"features", {"test": 1}, checkpoint_policy="journal-v1") as store:
        head_features(model, records, tensors, store, lambda: None)
        prepared = store.load_checkpoint(trusted=True)
    with RunStore(tmp_path/"critics", {"test": 2}, checkpoint_policy="journal-v1") as store:
        result = fit_critics(prepared, store, lambda: None)
        fitted = store.load_checkpoint(trusted=True)
    assert result["actor_preserved"]
    with RunStore(tmp_path/"archive", {"test": 3}, checkpoint_policy="journal-v1") as store:
        result = initial_fisher(fitted, prepared["train"], Recipe(rank=64), store, lambda: None)
        state = store.load_checkpoint(trusted=True)
    assert result["raw_sum_count"] == 3 and not result["initial_pi_used"]
    assert result["diagonal_relative_error"] < 1e-5
    assert state["learner"]["retired"] == 0
