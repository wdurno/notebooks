"""Explicit correction precision in A's single conditional likelihood."""

import copy
from dataclasses import asdict, dataclass, replace
import math

import numpy as np
import torch

from src.seeding import derive_component_seed
from .phase3_a_learner import Learner as TargetLearner, RepairedIncumbent


@dataclass(frozen=True)
class Condition:
    label: str
    beta: float
    pi: float


CONDITIONS = (Condition("A0", 0., .025), Condition("A-C", 4., .025),
              Condition("A-R", 0., .005), Condition("A-CR", 4., .005))


def correction_design(design, records, beta):
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("Correction precision must be finite and nonnegative")
    if any(type(row.get("coached", False)) is not bool for row in records):
        raise ValueError("Correction provenance must be boolean")
    mask = design.weights.new_tensor([row.get("coached", False) for row in records])
    # Conditioning on the delivered-correction flag changes the actor's
    # precision, including the normalized NLL, model Fisher and predictive KL.
    return replace(design, weights=design.weights + beta * mask)


class Learner(TargetLearner):
    def __init__(self, *args, beta, **kwargs):
        if not math.isfinite(beta) or beta < 0:
            raise ValueError("Correction precision must be finite and nonnegative")
        self.beta = float(beta)
        super().__init__(*args, backup="actor_mean", **kwargs)

    def design(self, records, *, generator="targets"):
        data, original, diagnostic = super().design(records, generator=generator)
        design = correction_design(original, records, self.beta)
        diagnostic = {**diagnostic, "awac_weight_min": float(original.weights.min()),
                      "awac_weight_max": float(original.weights.max()),
                      "weight_min": float(design.weights.min()), "weight_max": float(design.weights.max()),
                      "correction_fraction": sum(r.get("coached", False) for r in records) / len(records)}
        return data, design, diagnostic

    def state_dict(self):
        return {**super().state_dict(), "correction_beta": self.beta}

    def load_state_dict(self, state):
        if state.get("correction_beta") != self.beta:
            raise ValueError("Correction likelihood changed on resume")
        super().load_state_dict(state)


class Agent(RepairedIncumbent):
    def __init__(self, device, seed, state, *, variant=0):
        if type(variant) is not int or not 0 <= variant < len(CONDITIONS):
            raise ValueError("Unknown A teaching condition")
        super().__init__(device, seed, state, backup="actor_mean", update_every=4)
        self.condition = CONDITIONS[variant]
        original = self.learner
        recipe = replace(original.recipe, pi=self.condition.pi)
        self.learner = Learner(original.heads, recipe, seed, original.method, beta=self.condition.beta)
        initial = copy.deepcopy(original.state_dict())
        initial.update(recipe=asdict(recipe), correction_beta=self.condition.beta)
        self.learner.load_state_dict(initial)

    def observe(self, item):
        expected = "supervisor" if item.coached else "policy_sample"
        if (type(item.coached) is not bool or item.latent_source != expected
                or item.latent is None or item.latent.shape != (7,)
                or not bool(item.latent.isfinite().all())):
            raise ValueError("A requires verified executed residual and correction provenance")
        acquired = self.acquired
        self.acquired += 1
        record = dict(feature=item.obs.features[0], action=item.latent,
                      next_feature=item.next_obs.features[0], reward=item.reward,
                      discount=item.discount, **{"return": item.reward}, arrival=acquired,
                      coached=item.coached, latent_source=item.latent_source,
                      base_control=item.obs.controls[0].detach().cpu().clone(),
                      executed_control=item.action.detach().cpu().clone())
        if len(self.replay) >= self.learner.recipe.capacity:
            self.learner.retire(self.replay.popleft())
        self.replay.append(record)
        self.supervisor_labels += int(item.coached)
        self.policy_labels += int(not item.coached)
        if self.acquired % self.update_every:
            return
        background, config = list(self.replay)[:-1], self.learner.recipe
        for repeat in range(config.rounds):
            rng = np.random.default_rng(derive_component_seed(self.seed, f"awac:{acquired}:{repeat}"))
            idx = rng.choice(len(background), min(len(background), config.batch_size - 1), replace=False)
            result = self.learner.fit([record, *(background[i] for i in idx)], self.acquired)
            self.fits += 1
            self.fd_hits += int(any(row["fd"] > 0 for row in result["inner"]))
            self.ewc_hits += int(any(row["ewc_proposal_difference"] > 0 for row in result["inner"]))

    def stats(self):
        return {**super().stats(), "condition": asdict(self.condition)}

    def state_dict(self):
        return {**super().state_dict(), "teaching_schema": 1, "condition": asdict(self.condition)}

    def load_state_dict(self, state):
        if state.get("teaching_schema") != 1 or state.get("condition") != asdict(self.condition):
            raise ValueError("A teaching condition differs on resume")
        for record in state["replay"]:
            if (type(record.get("coached")) is not bool or record.get("latent_source")
                    != ("supervisor" if record["coached"] else "policy_sample")):
                raise ValueError("Saved replay lost correction provenance")
        super().load_state_dict(state)
