"""Unchanged category-A dynamics with new paired evaluation namespaces."""

import copy

import torch

from numerical_experiment.picar_alignment_coverage.trajectory import CoverageTrajectory
from numerical_experiment.picar_coaching.trajectory import episode_summary
from numerical_experiment.picar_evaluation_video import assert_unchanged
from numerical_experiment.picar_head_awac.likelihood import data_loss
from .config import panel_seed


class ShapeTrajectory(CoverageTrajectory):
    def __init__(self, *args, replica=0, label="H1", **kwargs):
        self.replica, self.condition_label = replica, label
        initial = kwargs.get("initial_evaluations")
        super().__init__(*args, condition="G", **kwargs)
        # Shared baseline performed the same sixteen evaluations; its clock
        # belongs before the first training episode in every paired condition.
        if initial and self.s["episode_counter"] == 0:
            self.s["episode_counter"] = sum(len(p["episodes"]) for p in initial)

    def evaluate(self):
        n = self.s["target"]
        count = 8 if n in (0, self.total) else 4
        before = copy.deepcopy(self.learner.state_dict())
        for environment in ("initial_A", "final_A"):
            panel = next((p for p in self.s["evaluations"]
                          if p["n"] == n and p["environment"] == environment), None)
            if panel is None:
                panel = {"n": n, "acquired_count": self.s["n"],
                         "environment": environment, "episodes": []}
                self.s["evaluations"].append(panel)
            for i in range(len(panel["episodes"]), count):
                self.episode(panel_seed(self.phase, self.replica, environment, i), environment=environment)
                self.s["current"]["panel_index"] = i
                self.label_episode()
                episode = self.s["current"]
                self.finish_episode()
                panel["episodes"].append(episode_summary(episode))
                self.save()
        assert_unchanged(before, self.learner.state_dict())
        self.s["stage"] = "done" if n == self.total else "collect"
        self.save()

    def label_episode(self):
        return self.label()

    def label(self):
        records = super().label()
        episode = self.s["current"]
        if episode["evaluation"] and records:
            before = copy.deepcopy(self.learner.state_dict())
            try:
                with torch.no_grad():
                    data, design, _ = self.learner.design(records)
                    output = self.learner.coordinates.predict(self.learner.vector,
                        data["feature"], data["action"])
                    parts = data_loss(output, data["action"], design)
                    episode.update(
                        heldout_actor_nll=float(parts["actor"].mean()),
                        heldout_critic_nll=float(parts["critic"].mean()),
                        heldout_critic_disagreement=float(parts["disagreement"].mean()),
                        heldout_td_rmse=float((((output["q1"]+output["q2"])/2
                                              -design.targets).square().mean()).sqrt()),
                        heldout_reference={"learner_version": self.learner.version,
                                           "targets": "current detached TD design; evaluation RNG restored"})
            finally:
                self.learner.load_state_dict(before)
        return records
