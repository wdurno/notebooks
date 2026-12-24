"""Proposal scoring uses only public causal features and admitted replay."""

from dataclasses import asdict
import torch

from src.robotics.actions import Calibration
from src.seeding import derive_component_seed

from .config import schedule
from .design import (calibrate_tilts, critic_coordinates, local_precision,
                     proposal_kl, proposal_probabilities, score_candidates, select_proposal)


def control(z):
    return Calibration().map_distribution(torch.cat((z, z.new_zeros(1))).softmax(-1))


def generator(root, role):
    return torch.Generator().manual_seed(derive_component_seed(root, role))


class Acquisition:
    def __init__(self, seed, bank=(), calibration=None, *, proposals=16):
        self.seed = seed
        self.proposals = proposals
        self.bank = bank
        self.calibration = calibration
        self.precision = None

    @torch.no_grad()
    def begin(self, learner, replay):
        if not self.bank:
            return
        if replay:
            x = critic_coordinates(learner, torch.stack([r["feature"].flatten() for r in replay]),
                                    torch.stack([r["action"] for r in replay])).x
        else:
            x = torch.empty(0, 25, dtype=torch.float64)
        self.precision = local_precision(x, replay_ids=[r["id"] for r in replay])
        states = torch.stack([r["feature"].flatten() for r in self.bank])
        left = critic_coordinates(learner, states, torch.stack([r["left"] for r in self.bank]))
        right = critic_coordinates(learner, states, torch.stack([r["right"] for r in self.bank]))
        self.contrasts = left.x - right.x
        self.gaps = left.q_min - right.q_min
        self.weights = torch.tensor([r["weight"] for r in self.bank], dtype=torch.float64)

    def candidates(self, learner, feature, n):
        rng = generator(self.seed, f"proposals:{n}")
        mean = learner.choose(feature, explore=False)
        return mean + learner.recipe.exploration_std * torch.randn((self.proposals, 7), generator=rng)

    def scores(self, learner, feature, candidates):
        x = critic_coordinates(learner, feature.flatten(), candidates).x
        return score_candidates(self.precision, x, self.contrasts, self.gaps, self.weights)

    def choose(self, learner, feature, arm, n, *, probe=None):
        candidates = self.candidates(learner, feature, n)
        uniform = float(torch.rand((), generator=generator(self.seed, f"categorical:{n}"), dtype=torch.float64))
        baseline = torch.full((self.proposals,), 1. / self.proposals, dtype=torch.float64)
        ordinary = int(select_proposal(baseline, uniform))
        rule = {"V": "v", "C": "c", "HC": "c"}.get(arm)
        tilt = schedule(n)["tilt"] if probe is None else float(probe)
        raw = torch.zeros_like(baseline)
        p = baseline
        if rule and tilt and self.bank:
            scores = self.scores(learner, feature, candidates)
            raw = getattr(scores, rule)
            calibration = self.calibration[rule]
            p = proposal_probabilities(raw, calibration["scale"], calibration["strength"], tilt)
        chosen = int(select_proposal(p, uniform))
        return candidates[chosen], {
            "proposal_ids": [f"{n}:{i}" for i in range(self.proposals)],
            "candidates": candidates.tolist(), "allowed": [True] * self.proposals,
            "scores": raw.tolist(), "probabilities": p.tolist(),
            "ordinary": ordinary, "chosen": chosen, "rule": rule, "tilt": tilt if rule else 0.,
            "ordinary_controls": asdict(control(candidates[ordinary])),
            "kl": float(proposal_kl(p, baseline)),
        }


def make_bank(learner, records, seed):
    """A fixed set of different, reachable public proposals, before branch outcomes."""
    chooser = Acquisition(seed)
    bank = []
    for i, row in enumerate(records):
        a = chooser.candidates(learner, row["feature"], i)
        vectors = [control(z) for z in a]
        left = min(range(len(vectors)), key=lambda k: vectors[k].steering_rad)
        right = max(range(len(vectors)), key=lambda k: vectors[k].steering_rad)
        forward = max(range(len(vectors)), key=lambda k: vectors[k].drive_mps)
        reverse = min(range(len(vectors)), key=lambda k: vectors[k].drive_mps)
        straight = min(range(len(vectors)), key=lambda k: abs(vectors[k].steering_rad) - .2*vectors[k].drive_mps)
        l, r = ((left, right), (left if i % 2 else right, straight), (reverse, forward))[i % 3]
        if l != r and vectors[l] != vectors[r]:
            bank.append({"feature": row["feature"], "left": a[l], "right": a[r], "source_id": row["id"]})
    if len(bank) < 2:
        raise ValueError("design bank has insufficient physical action diversity")
    for row in bank:
        row["weight"] = 1. / len(bank)
    return bank


def calibrate(learner, bank, records, seed, *, populated=None):
    chooser = Acquisition(seed, bank)
    v, c = [], []
    for group, replay in ((records[::2], []), (records[1::2], populated or [])):
        chooser.begin(learner, replay)
        for i, row in enumerate(group):
            candidates = chooser.candidates(learner, row["feature"], i)
            scores = chooser.scores(learner, row["feature"], candidates)
            v.append(scores.v)
            c.append(scores.c)
    v, c = torch.stack(v), torch.stack(c)
    result = asdict(calibrate_tilts(v, c))
    result["same_max_fraction"] = float((v.argmax(-1) == c.argmax(-1)).double().mean())
    result["decisions"] = len(v)
    return result
