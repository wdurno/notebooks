"""Tiny real simulator recovery with frozen fake features, never a VLM."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_head_awac.model import Heads
from numerical_experiment.picar_head_awac.learner import Learner
from numerical_experiment.picar_coaching.config import recipe
from numerical_experiment.picar_evaluation_video import assert_unchanged
from numerical_experiment.picar_initialization_repair import execution


class Features:
    def __init__(self, *args):
        pass

    def __call__(self, history):
        return torch.linspace(-1, 1, 64)

    def clear(self):
        pass


def test_clock_correction_is_limited_to_the_same_float32_tick():
    values = []
    def record(receipt, **kwargs):
        values.append(kwargs["decision_time_s"])
    coach = execution.ClockCheckedCoach(SimpleNamespace(record_action=record))
    coach.record_action({}, generated_at_s=1.45, decision_time_s=1.4500000476837158)
    coach.record_action({}, generated_at_s=1.45, decision_time_s=1.45001)
    assert values == [1.45, 1.45001]


@pytest.mark.parametrize("interface", ["old", "new"])
def test_heldout_pause_resume_keeps_one_episode_and_no_learning(tmp_path, monkeypatch, interface):
    from numerical_experiment.picar_head_awac import trajectory as old
    from numerical_experiment.picar_coaching import trajectory as new
    for module in (old, new):
        previous = module.simulator
        monkeypatch.setattr(module, "simulator", lambda *a, _old=previous, **k: replace(
            _old(*a, **k), deadline_s=1.5, control_interval_s=.5, width=32, height=24))
    monkeypatch.setattr(execution, "FrozenFeatures", Features)
    monkeypatch.setattr("numerical_experiment.picar_evaluation_video.render_video", lambda *a, **k: [])
    monkeypatch.setattr("numerical_experiment.picar_coaching.video.render_video", lambda *a, **k: [])
    learner = Learner(Heads(), recipe(), 31, "td_fd")
    before = copy.deepcopy(learner.state_dict())
    output = tmp_path / "panel"
    checks = []

    def stop():
        checks.append(1)
        if len(checks) == 2:
            raise InterruptedError("forced boundary")

    kwargs = dict(panels=[{"environment": "initial_A", "seeds": [1]}], interface=interface)
    model, scorer = SimpleNamespace(encoder=None), SimpleNamespace(score_rgb=lambda image: {"score": 1.})
    with RunStore(output, {"test": True}, checkpoint_policy="journal-v1") as store:
        with pytest.raises(InterruptedError, match="forced boundary"):
            execution.evaluate(model, learner, scorer, store, stop, **kwargs)
        assert store.load_checkpoint(trusted=True)["current"] is not None
    with RunStore(output, {"test": True}, resume=True, checkpoint_policy="journal-v1") as store:
        result = execution.evaluate(model, learner, scorer, store, lambda: None, **kwargs)
        saved = store.load_checkpoint(trusted=True)
        assert saved["n"] == 0 and len(result["episodes"]) == 1
        assert saved["stage"] == "done"
        assert result["new_training_observations"] == 0
        assert_unchanged(before, learner.state_dict())
