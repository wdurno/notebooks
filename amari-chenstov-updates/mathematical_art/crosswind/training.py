"""One on-policy actor-critic update per complete, frozen-policy batch."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from types import MappingProxyType

import numpy as np
import torch
from torch.nn import functional as F

from ._io import atomic_write
from .game import OBSERVATION_SIZE, GameConfig, seed_for
from .policy import Actor, AdapterActor, Critic
from .rollout import rollout, summarize


@dataclass(frozen=True)
class TrainConfig:
    episodes_per_batch: int = 32
    actor_lr: float = 0.0015
    critic_lr: float = 0.002
    discount: float = 0.995
    entropy_weight: float = 0.015
    max_grad_norm: float = 1.0

    def __post_init__(self):
        if (self.episodes_per_batch <= 0
                or not all(math.isfinite(x) for x in (self.actor_lr, self.critic_lr,
                    self.discount, self.entropy_weight, self.max_grad_norm))
                or self.actor_lr <= 0 or self.critic_lr <= 0
                or not 0 < self.discount <= 1 or self.entropy_weight < 0
                or self.max_grad_norm <= 0):
            raise ValueError("invalid Crosswind training configuration")


@dataclass(frozen=True)
class UpdateEvent:
    step: int
    state: Mapping[str, torch.Tensor]
    score: float
    metrics: Mapping
    rng: np.random.Generator
    seed: int


def rewards_to_go(rewards, discount):
    returns = np.empty_like(rewards, dtype=np.float32)
    total = np.zeros(rewards.shape[0], dtype=np.float32)
    for t in range(rewards.shape[1] - 1, -1, -1):
        total = rewards[:, t] + discount * total
        returns[:, t] = total
    return returns


class Trainer:
    """Independent critic; immutable episode batches; callback at acceptance.

    For a discounted start-state objective the return-to-go multiplies
    each policy score with an outer discount for its action time. The critic
    is evaluated before it sees this batch and is detached from policy loss.
    """

    def __init__(self, config=TrainConfig(), *, seed=0, actor=None, game=GameConfig()):
        if actor is not None and not isinstance(actor, (Actor, AdapterActor)):
            raise TypeError("expected a Crosswind Actor or AdapterActor")
        self.config = config
        self.seed = int(seed)
        self.game = game
        self.actor = Actor(seed) if actor is None else actor
        self.critic = Critic(seed).to(next(self.actor.parameters()))
        self.actor_params = [p for p in self.actor.parameters() if p.requires_grad]
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.step = 0
        self.last_metrics = None

    def update(self, callback=None):
        config = self.config
        start = self.step * config.episodes_per_batch
        seeds = [seed_for(self.seed, "train-episode", i)
                 for i in range(start, start + config.episodes_per_batch)]
        flight = rollout(self.actor, seeds, game=self.game, policy_id=f"training-step-{self.step}")
        parameter = next(self.actor.parameters())
        states = torch.from_numpy(flight.observations[:, :-1]).to(parameter).reshape(
            -1, OBSERVATION_SIZE)
        actions = torch.from_numpy(flight.actions).to(device=parameter.device, dtype=torch.long)
        returns = torch.from_numpy(rewards_to_go(flight.rewards, config.discount)).to(parameter)
        time_weight = config.discount ** torch.arange(self.game.horizon, device=parameter.device,
                                                      dtype=parameter.dtype)

        logits = self.actor(states).reshape(*actions.shape, 3)
        log_probs = logits.log_softmax(dim=-1)
        chosen = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        values = self.critic(states).reshape_as(returns)
        advantage = returns - values.detach()
        actor_loss = -(time_weight * (advantage * chosen + config.entropy_weight * entropy)).mean()
        critic_loss = F.mse_loss(values, returns)
        if not (torch.isfinite(actor_loss) & torch.isfinite(critic_loss)):
            raise FloatingPointError("nonfinite Crosswind loss: neither optimizer updated")

        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        (actor_loss + critic_loss).backward()
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(
            self.actor_params, config.max_grad_norm, error_if_nonfinite=True)
        critic_grad_norm = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        self.actor_optimizer.step()
        self.critic_optimizer.step()
        self.step += 1
        self.last_metrics = dict(
            **summarize(flight), step=self.step, cumulative_episodes=start + len(seeds),
            cumulative_observations=(start + len(seeds)) * self.game.horizon,
            actor_loss=float(actor_loss.detach()), critic_loss=float(critic_loss.detach()),
            actor_grad_norm=float(actor_grad_norm), critic_grad_norm=float(critic_grad_norm),
        )
        if callback is not None:
            event_seed = seed_for(self.seed, "accepted-update-callback", self.step)
            event = UpdateEvent(
                self.step, MappingProxyType({name: value.detach().cpu().clone()
                    for name, value in self.actor.state_dict().items()}),
                self.last_metrics["mean_return"], MappingProxyType(deepcopy(self.last_metrics)),
                np.random.default_rng(event_seed), event_seed,
            )
            # The fit uses addressed episode seeds, not the callback's RNG.
            # Also contain ordinary torch RNG use by observational callbacks.
            devices = [parameter.device.index] if parameter.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(event_seed)
                if parameter.is_cuda:
                    torch.cuda.default_generators[parameter.device.index].manual_seed(event_seed)
                callback(event)
        return deepcopy(self.last_metrics)

    def state_dict(self):
        """Resume boundary including optimizers; RNGs are addressed by seed/step."""
        adapter = isinstance(self.actor, AdapterActor)
        arch = dict(kind="adapter" if adapter else "full",
                    temperature=self.actor.base.temperature if adapter else self.actor.temperature)
        if adapter:
            arch.update(kappa=self.actor.kappa, contrast=self.actor.contrast)
        return dict(
            schema=1, config=asdict(self.config), game=asdict(self.game), seed=self.seed,
            step=self.step, architecture=arch, actor=self.actor.state_dict(),
            critic=self.critic.state_dict(), actor_optimizer=self.actor_optimizer.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(), last_metrics=self.last_metrics,
        )

    def save(self, path, *, replace=False):
        atomic_write(path, lambda handle: torch.save(self.state_dict(), handle), replace=replace)

    @classmethod
    def load(cls, path, *, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        if data["schema"] != 1:
            raise ValueError("unsupported Crosswind checkpoint schema")
        arch = data["architecture"]
        prefix = "base." if arch["kind"] == "adapter" else ""
        weight = data["actor"][prefix + "network.0.weight"]
        actor = Actor(temperature=arch["temperature"]).to(weight)
        if arch["kind"] == "adapter":
            actor = AdapterActor(actor, kappa=arch["kappa"], contrast=arch["contrast"])
        elif arch["kind"] != "full":
            raise ValueError("unsupported Crosswind actor kind")
        trainer = cls(TrainConfig(**data["config"]), seed=data["seed"], actor=actor,
                      game=GameConfig(**data["game"]))
        trainer.actor.load_state_dict(data["actor"])
        trainer.critic.load_state_dict(data["critic"])
        trainer.actor_optimizer.load_state_dict(data["actor_optimizer"])
        trainer.critic_optimizer.load_state_dict(data["critic_optimizer"])
        trainer.step = data["step"]
        trainer.last_metrics = data["last_metrics"]
        return trainer
