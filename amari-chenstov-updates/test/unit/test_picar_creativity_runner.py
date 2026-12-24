"""Cutoff, coupled gates and CPU episode recovery acceptance."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_stm_shape.learner import Learner
from numerical_experiment.picar_stm_shape.model import Heads
from numerical_experiment.picar_creativity.acquisition import Acquisition
from numerical_experiment.picar_creativity.campaign import fingerprints
from numerical_experiment.picar_creativity.config import CONDITIONS, schedule
from numerical_experiment.picar_creativity.trajectory import BudgetWorker, CreativityTrajectory


def test_practice_schedule():
    counts = [sum(schedule(i)["coaching_probability"] for i in range(a, b))
              for a, b in zip((0, 256, 512, 1536), (256, 512, 1536, 2048))]
    assert counts == pytest.approx([128., 80., 64., 0.])
    assert schedule(512)["difficulty"] == 0.
    assert schedule(1536)["difficulty"] == 1.
    assert schedule(1536)["tilt"] == .25
    assert "numerical_experiment/picar_creativity/campaign.py" in fingerprints()


def test_budget_worker_does_not_request_another_interval():
    from src.robotics.protocol import StepResult, RewardComponents

    calls = []
    reply = StepResult(None, None, RewardComponents(1., 1., -5., False), False, False, None)
    worker = SimpleNamespace(config=None, harvest=lambda: reply, pause=lambda: calls.append("pause"))
    budget = BudgetWorker(worker, 2, 1)
    result = budget.harvest()
    assert result.truncated and not result.terminated and result.end_reason == "budget"
    assert result.reward_components.terminal_bonus == -5.
    assert calls == ["pause"]
    with pytest.raises(RuntimeError, match="already exhausted"):
        budget.harvest()


class Features:
    def __call__(self, history):
        return torch.zeros(128)

    def clear(self):
        pass


class Scorer:
    def score_rgb(self, image):
        return {"score": 0.}


def test_exact_budget_and_interrupted_resume(tmp_path):
    pytest.importorskip("pybullet")
    torch.set_num_threads(1)
    config = {"test": "budget-and-resume"}

    def make(store, check):
        learner = Learner(Heads("H1"), replace(Recipe(), rank=0, rounds=1, steps=1), 7, "td_fd")
        return CreativityTrajectory(learner, Features(), Scorer(), store, check,
            model=SimpleNamespace(encoder=None), label="R", phase="smoke", seed=7,
            total=3, checkpoints=(0, 3), acquisition=Acquisition(7), enforce_readiness=False)

    with RunStore(tmp_path / "unit", config) as store:
        def pause():
            if runner.s["n"] >= 1:
                raise InterruptedError("test pause")
        runner = make(store, pause)
        with pytest.raises(InterruptedError):
            runner.episode(13)
        assert runner.s["n"] == 1
    with RunStore(tmp_path / "unit", config, resume=True) as store:
        runner = make(store, lambda: None)
        ep = runner.episode(13)
        assert ep["end_reason"] == "budget"
        assert runner.s["n"] == len(ep["rows"]) == 3
        assert len({r["id"] for r in ep["rows"]}) == 3
        records = runner.label()
        assert records and records[-1]["discount"] > 0.
        runner.finish_episode()
        assert ep["budget_truncated"] and ep["interval_count"] == 3
        assert not ep["clean_success"]


@pytest.mark.parametrize("arm", CONDITIONS)
def test_zero_tilt_recovers_the_identical_action(arm):
    learner = Learner(Heads("H1"), Recipe(), 7, "td_fd")
    acquisition = Acquisition(17)
    x = torch.zeros(128)
    ordinary, _ = acquisition.choose(learner, x, "R", 2048)
    action, metadata = acquisition.choose(learner, x, arm, 2048)
    assert torch.equal(ordinary, action)
    assert metadata["ordinary"] == metadata["chosen"]
