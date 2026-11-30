"""Keep original evidence and splits intact through the initialization repair."""

import copy

import pytest
import torch

from numerical_experiment.picar_initialization_repair.data import new_records
from numerical_experiment.picar_initialization_repair.sources import validate_union


def records():
    return [{"id": str(i), "episode_id": f"episode-{i}", "teacher_probabilities": torch.ones(8)/8}
            for i in range(30)]


def test_new_episode_splits_are_frozen_paired_and_do_not_mutate_sources():
    original = records()
    before = copy.deepcopy(original)
    u = new_records({"initial_records": original}, "U")
    g = new_records({"initial_records": original}, "G")
    assert [r["validation"] for r in u] == [r["validation"] for r in g]
    assert [r["episode_id"] for r in u] == [r["episode_id"] for r in g]
    assert not {r["id"] for r in u} & {r["id"] for r in g}
    assert all(torch.equal(a["teacher_probabilities"], b["teacher_probabilities"])
               and a["id"] == b["id"] for a, b in zip(original, before))
    assert "origin" not in original[0]


def test_union_rejects_duplicate_evidence_and_episode_leakage():
    good = [{"id": "a", "episode_id": "ep1", "validation": False},
            {"id": "b", "episode_id": "ep2", "validation": True}]
    assert validate_union(good)["train_count"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        validate_union(good + [good[0]])
    with pytest.raises(ValueError, match="split"):
        validate_union(good + [{"id": "c", "episode_id": "ep1", "validation": True}])


def test_behavior_summarizes_task_returns_not_imitation_losses():
    from numerical_experiment.picar_initialization_repair.campaign import behavior
    result = behavior({"evaluations": [{"environment": "initial_A", "episodes": [
        {"success": True, "raw_return": 12., "heldout_nll": 100.},
        {"success": False, "raw_return": -2., "heldout_nll": -100.}]}]})
    assert result["initial_A"] == {"successes": 1, "episodes": 2, "mean_return": 5.}


def test_original_and_no_cue_live_history_have_identical_causal_inputs():
    from dataclasses import replace
    from src.robotics.simulator import PyBulletBackend
    from numerical_experiment.picar.fix3_student import _History
    from numerical_experiment.picar_coaching.history import History
    from numerical_experiment.picar_head_awac.config import configuration, simulator
    from numerical_experiment.picar.models import batch_digest
    cfg = replace(simulator(fixed="initial_A"), realtime=False, width=32, height=24)
    with PyBulletBackend(cfg, run_id="incumbent-no-cue-parity") as sim:
        obs = sim.reset(seed=1)
        old = _History(configuration("width6_signed_square"), cfg)
        new = History(configuration("width6_signed_square"), cfg)
        new.update([], [], instruction_ids=[])
        assert batch_digest(old(obs)) == batch_digest(new(obs))
        obs = sim.advance(12, training=False).observation
        assert batch_digest(old(obs)) == batch_digest(new(obs))


def test_teacher_separates_task_without_removing_operator_history_or_mutating_inputs():
    from numerical_experiment.picar_initialization_repair.execution import teacher_context
    from numerical_experiment.picar.fix2_data import TASK
    value = {"contexts": [[{"text": TASK, "issued_at": 0.},
        {"text": "Steer right.", "issued_at": 1., "completed_at": 2.}]],
        "status_events": [[{"available_at": 2., "text": "completed"}]]}
    before = copy.deepcopy(value)
    output = teacher_context(value)
    assert value == before
    assert output["contexts"][0] == [before["contexts"][0][1]]
    assert output["status_events"] == before["status_events"]
