import hashlib

import pytest
import torch
from torch import nn

from numerical_experiment.picar_alignment_coverage.model import CoverageStudent
from numerical_experiment.picar_alignment_coverage.data import TensorRows
from numerical_experiment.picar_alignment_coverage.numerics import distill
from numerical_experiment.picar.storage import RunStore


class Encoder(nn.Module):
    hidden_size = 12
    context_length = 4


def dataset(root):
    tensors = TensorRows(root, writable=True)
    generator = torch.Generator().manual_seed(45)
    records = []
    for i in range(9):
        v = tensors.put(hashlib.sha256(f"v:{i}".encode()).hexdigest(), torch.randn(6, 12, generator=generator))
        c = tensors.put(hashlib.sha256(f"c:{i}".encode()).hexdigest(), torch.randn(12, generator=generator))
        length = i%2+1
        records.append({"id": str(i), "episode_id": f"ep:{i//3}", "validation": i>=6,
            "rows": [{"visual": v, "context": c}]*length, "grid": [2, 3],
            "controls": torch.zeros(1, length, 4), "elapsed": torch.ones(1, length, 1),
            "teacher_probabilities": torch.nn.functional.one_hot(torch.tensor(i%3), 8).float(),
            "guided": bool(i%2)})
    return records, tensors


def test_interrupted_fit_resumes_without_new_observations(tmp_path):
    records, tensors = dataset(tmp_path/"tensors")
    with RunStore(tmp_path/"reference", {"test": 1}, checkpoint_policy="journal-v1") as store:
        distill(CoverageStudent(Encoder()), records, tensors, store, lambda: None, max_epochs=2)
        expected = store.load_checkpoint(trusted=True)
    with pytest.raises(InterruptedError):
        with RunStore(tmp_path/"resumed", {"test": 1}, checkpoint_policy="journal-v1") as store:
            calls = []
            def stop():
                calls.append(1)
                if len(calls) == 2:
                    raise InterruptedError("test interruption")
            distill(CoverageStudent(Encoder()), records, tensors, store, stop, max_epochs=2)
    with RunStore(tmp_path/"resumed", {"test": 1}, resume=True, checkpoint_policy="journal-v1") as store:
        result = distill(CoverageStudent(Encoder()), records, tensors, store, lambda: None, max_epochs=2)
        actual = store.load_checkpoint(trusted=True)
    assert result["train_count"] == 6
    assert result["exposures"] == 12
    assert actual["curves"] == expected["curves"]
    for key, value in expected["parameters"].items():
        torch.testing.assert_close(actual["parameters"][key], value, rtol=0, atol=0)


def test_accepted_representation_critic_and_equal_weight_fisher_handoff(tmp_path):
    from numerical_experiment.picar_alignment_coverage.data import head_features
    from numerical_experiment.picar_alignment_coverage.numerics import fit_critics, initial_fisher
    from numerical_experiment.picar_head_awac.learner import Recipe
    from numerical_experiment.picar_head_awac.model import Heads
    from numerical_experiment.picar_alignment_coverage.learner import Learner
    from numerical_experiment.picar_coaching.initialization import representation_parameters, restore_representation
    from numerical_experiment.picar_spatial_student.data import load_state
    records, tensors = dataset(tmp_path/"tensors")
    for i, record in enumerate(records):
        record.update(next_rows=record["rows"], next_controls=record["controls"],
            next_elapsed=record["elapsed"], action=torch.zeros(7), reward=torch.tensor(.01),
            discount=torch.tensor(.98), **{"return": torch.tensor(.1)}, arrival=i, visits=0)
    model = CoverageStudent(Encoder())
    selected_path = tmp_path/"selected"
    with RunStore(selected_path, {"test": "selected"}, checkpoint_policy="journal-v1") as store:
        store.checkpoint({"parameters": representation_parameters(model), "selected": {"scale": 4}})
        store.complete({"scale": 4})
    with RunStore(tmp_path/"features", {"test": 1}, checkpoint_policy="journal-v1") as store:
        head_features(model, records, tensors, store, lambda: None)
        prepared = store.load_checkpoint(trusted=True)
    assert len(prepared["train"]) == 6
    with RunStore(tmp_path/"critics", {"test": 2}, checkpoint_policy="journal-v1") as store:
        result = fit_critics(prepared, store, lambda: None)
        fitted = store.load_checkpoint(trusted=True)
    assert result["actor_preserved"]
    torch.testing.assert_close(fitted["selected_heads"]["actor.ltm.weight"], model.action_head.weight)
    recipe = Recipe(rank=64, steps=3)
    fisher_path = tmp_path/"fisher"
    with RunStore(fisher_path, {"test": 3}, checkpoint_policy="journal-v1") as store:
        result = initial_fisher(fitted, prepared["train"], recipe, store, lambda: None)
        store.complete(result)
    assert result["raw_sum_count"] == 6
    assert not result["initial_pi_used"]
    assert result["diagonal_relative_error"] < 1e-5
    assert result["archive"]["minimum_residual"] >= 0

    paths = [p for root in (selected_path, fisher_path) for p in root.rglob("*") if p.is_file()]
    sealed = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with RunStore(tmp_path/"online", {"test": "later"}, checkpoint_policy="journal-v1") as store:
        for step in range(5):
            store.checkpoint({"step": step})
    assert len(list((tmp_path/"online").rglob("state.pt"))) == 2
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in sealed.items())

    selected = load_state(selected_path)
    restored_model = CoverageStudent(Encoder())
    with torch.no_grad():
        restored_model.visual_projection.weight.add_(1.)
    restore_representation(restored_model, selected["parameters"])
    for key, value in representation_parameters(model).items():
        torch.testing.assert_close(representation_parameters(restored_model)[key], value, rtol=0, atol=0)

    initialized = load_state(fisher_path)["learner"]
    restored = Learner(Heads(hidden=128, seed=123), recipe, 456, "td_fd")
    restored.load_state_dict(initialized)
    for key in ("vector", "anchor", "target", "moment"):
        torch.testing.assert_close(getattr(restored, key), initialized[key], rtol=0, atol=0)
    torch.testing.assert_close(restored.archive.diagonal, initialized["archive"]["diagonal"], rtol=0, atol=0)
    torch.testing.assert_close(restored.archive.factor, initialized["archive"]["factor"])
    torch.testing.assert_close(restored.heads.actor.ltm.weight, model.action_head.weight, rtol=0, atol=0)
    for key, generator in restored.generators.items():
        assert torch.equal(generator.get_state(), initialized["rng"][key])
    assert restored.retired == restored.version == 0
