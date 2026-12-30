"""Smooth categorical policies; the critic is never part of policy geometry."""

import math

import torch
from torch import nn

from .game import OBSERVATION_SIZE, approach_group, seed_for


def _network(width):
    return nn.Sequential(
        nn.Linear(OBSERVATION_SIZE, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, width),
    )


class Actor(nn.Module):
    """A 3x64 tanh network; forward returns effective categorical logits."""

    def __init__(self, seed=0, temperature=1.0):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = float(temperature)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed_for(seed, "actor-init"))
            self.network = _network(3)
            for layer in self.network[::2]:
                nn.init.xavier_uniform_(layer.weight, gain=1.0)
                nn.init.zeros_(layer.bias)
            with torch.no_grad():
                self.network[-1].weight.mul_(0.05)

    def forward(self, observations):
        return self.network(observations) / self.temperature


class AdapterActor(nn.Module):
    """Trainable chart (a, b) on an independent frozen snapshot of the base."""

    def __init__(self, base, x=(0., 0.), kappa=0.9, contrast=1.0):
        super().__init__()
        if not isinstance(base, Actor):
            raise TypeError("base must be a Crosswind Actor")
        if not math.isfinite(kappa) or not math.isfinite(contrast) or contrast <= 0:
            raise ValueError("expected finite coupling and positive finite contrast")
        template = next(base.parameters())
        self.base = Actor(temperature=base.temperature).to(template)
        self.base.load_state_dict(base.state_dict())
        self.base.requires_grad_(False)
        self.kappa = float(kappa)
        self.contrast = float(contrast)
        chart = torch.as_tensor(x, dtype=template.dtype, device=template.device).detach().clone()
        if chart.shape != (2,) or not torch.isfinite(chart).all():
            raise ValueError("expected a finite two-dimensional chart point")
        self.x = nn.Parameter(chart)
        self.register_buffer("steering_contrast", template.new_tensor([-1., 0., 1.]) * contrast)

    def forward(self, observations):
        a, b = self.x.unbind()
        group = approach_group(observations)
        level = torch.where(group == 0, a, torch.where(group == 1, b, self.kappa * a * b))
        return self.base(observations) + level[..., None] * self.steering_contrast


class Critic(nn.Module):
    """Separate action-independent baseline for the episodic reward-to-go."""

    def __init__(self, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed_for(seed, "critic-init"))
            self.network = _network(1)
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def forward(self, observations):
        return self.network(observations).squeeze(-1)


def prediction_embedding(actor, states, weights):
    """The frozen-probe square-root prediction embedding, flattened in order."""
    logits = actor(states)
    return (2 * weights.sqrt()[..., None] * (0.5 * logits.log_softmax(-1)).exp()).flatten()
