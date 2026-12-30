"""A-only action-provenance repair and a separately named TD-target contrast."""

from dataclasses import replace

import torch

from . import incumbent
from .phase3_a_actions import propose
from .phase3_incumbent import Incumbent


BACKUPS = ("sampled", "actor_mean")


@torch.no_grad()
def mean_target(learner, data):
    zero = torch.zeros_like(data["action"])
    mean = learner.coordinates.predict(learner.target, data["next_feature"], zero)["mean"]
    out = learner.coordinates.predict(learner.target, data["next_feature"], mean)
    return data["reward"] + data["discount"] * torch.minimum(out["q1"], out["q2"])


class Learner(incumbent.Learner):
    def __init__(self, *args, backup, **kwargs):
        if backup not in BACKUPS:
            raise ValueError("Unknown A repair backup")
        self.backup, self.last_fit = backup, None
        super().__init__(*args, **kwargs)

    def design(self, records, *, generator="targets"):
        data, design, diagnostic = super().design(records, generator=generator)
        if self.backup == "actor_mean":
            # Change only the Bellman target. Keep the advantage baseline,
            # integration draws, likelihood and Fisher/FD variances fixed.
            design = replace(design, targets=mean_target(self, data))
            diagnostic = {**diagnostic, "target_min": float(design.targets.min()),
                          "target_max": float(design.targets.max())}
        return data, design, diagnostic

    def fit(self, *args, **kwargs):
        result = super().fit(*args, **kwargs)
        self.last_fit = {key: result[key] for key in (
            "data_nll", "actor_nll", "critic_nll", "td_residual_rmse", "target_mean",
            "weight_min", "weight_max", "fd", "ewc_proposal_difference", "step_norm")}
        return result


class RepairedIncumbent(Incumbent):
    def __init__(self, device, seed, state, *, backup, update_every=4):
        super().__init__(device, seed, state, update_every=update_every)
        original = self.learner
        self.learner = Learner(original.heads, original.recipe, seed, original.method, backup=backup)
        self.learner.load_state_dict(original.state_dict())
        self.backup = backup
        self.policy_labels = self.supervisor_labels = 0

    def propose(self, frame, *, explore):
        residual = self.learner.choose(frame.features[0], explore=explore)
        return propose(frame, residual, source="policy_sample" if explore else "policy_mean")

    def observe(self, item):
        expected = "supervisor" if item.coached else "policy_sample"
        if item.latent_source != expected:
            raise ValueError("A repair requires the accepted policy/supervisor residual provenance")
        super().observe(item)
        self.supervisor_labels += int(item.coached)
        self.policy_labels += int(not item.coached)

    def stats(self):
        return {**super().stats(), "backup": self.backup, "cadence": self.update_every,
                "policy_residual_labels": self.policy_labels, "supervisor_residual_labels": self.supervisor_labels,
                "provenance_ok": self.policy_labels + self.supervisor_labels == self.acquired,
                "last_fit": self.learner.last_fit}

    def state_dict(self):
        return {**super().state_dict(), "a_repair_schema": 1, "backup": self.backup,
                "update_every": self.update_every, "policy_labels": self.policy_labels,
                "supervisor_labels": self.supervisor_labels, "last_fit": self.learner.last_fit}

    def load_state_dict(self, state):
        if (state.get("a_repair_schema") != 1 or state.get("backup") != self.backup
                or state.get("update_every") != self.update_every):
            raise ValueError("The repaired action/backup/cadence contract differs")
        super().load_state_dict(state)
        self.policy_labels, self.supervisor_labels = state["policy_labels"], state["supervisor_labels"]
        self.learner.last_fit = state["last_fit"]
        if self.policy_labels + self.supervisor_labels != self.acquired:
            raise ValueError("Repaired residual and acquisition counts differ")
